//! Spread CPU work over threads while the caller stays free to notice that a
//! job was cancelled.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

use crate::{CoreError, CoreResult};

/// How often the calling thread runs the checkpoint while it waits.
const POLL: Duration = Duration::from_millis(100);

pub(crate) fn available_threads() -> usize {
    thread::available_parallelism().map_or(1, |count| count.get())
}

/// Tells work in progress that nobody waits for its result any more.
#[derive(Default)]
pub(crate) struct Stop(AtomicBool);

impl Stop {
    pub(crate) fn check(&self) -> CoreResult<()> {
        if self.0.load(Relaxed) {
            return Err(CoreError::Cancelled);
        }
        Ok(())
    }
}

/// Run `work` for every item on up to `workers` threads and return the results
/// in the order of the items. After an error no further item is started, and the
/// error of the earliest item is returned.
///
/// `checkpoint` runs on the calling thread. When it fails, work that calls
/// [`Stop::check`] ends early, and the error of the checkpoint is returned.
pub(crate) fn map<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    work: impl Fn(&T, &Stop) -> CoreResult<R> + Sync,
    mut checkpoint: impl FnMut() -> CoreResult<()>,
) -> CoreResult<Vec<R>> {
    let stop = Stop::default();
    let next = AtomicUsize::new(0);
    let run = |sender: mpsc::Sender<(usize, CoreResult<R>)>| {
        while stop.check().is_ok() {
            let index = next.fetch_add(1, Relaxed);
            let Some(item) = items.get(index) else {
                break;
            };
            let result = work(item, &stop);
            if result.is_err() {
                next.store(items.len(), Relaxed);
            }
            if sender.send((index, result)).is_err() {
                break;
            }
        }
    };
    let mut results: Vec<Option<CoreResult<R>>> = items.iter().map(|_| None).collect();
    thread::scope(|scope| {
        let (sender, finished) = mpsc::channel();
        for _ in 0..workers.max(1).min(items.len()) {
            let sender = sender.clone();
            scope.spawn(|| run(sender));
        }
        drop(sender);
        loop {
            match finished.recv_timeout(POLL) {
                Ok((index, result)) => results[index] = Some(result),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            }
            if let Err(error) = checkpoint() {
                stop.0.store(true, Relaxed);
                return Err(error);
            }
        }
    })?;
    // Items start in order, so every item before the first error has a result.
    results.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_keep_their_order_and_the_first_error_wins() {
        let items: Vec<u64> = (0..200).collect();
        for workers in [0, 1, 7] {
            let doubled = map(&items, workers, |item, _| Ok(item * 2), || Ok(())).unwrap();
            assert_eq!(
                doubled,
                items.iter().map(|item| item * 2).collect::<Vec<_>>()
            );
            let error = map(
                &items,
                workers,
                |item, _| match item {
                    20.. => Err(CoreError::InvalidInput(item.to_string())),
                    _ => Ok(()),
                },
                || Ok(()),
            )
            .unwrap_err();
            assert_eq!(error.to_string(), "invalid request: 20");
        }
        assert!(
            map(&[0; 0], 4, |_, _| Ok(()), || Ok(()))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_failed_checkpoint_stops_work_in_progress() {
        let started = AtomicUsize::new(0);
        let result = map(
            &[(); 100],
            4,
            |_, stop| {
                started.fetch_add(1, Relaxed);
                loop {
                    stop.check()?;
                    thread::sleep(Duration::from_millis(1));
                }
            },
            || -> CoreResult<()> { Err(CoreError::Cancelled) },
        );
        assert!(matches!(
            result,
            Result::<Vec<()>, _>::Err(CoreError::Cancelled)
        ));
        assert!(started.load(Relaxed) <= 4);
    }
}
