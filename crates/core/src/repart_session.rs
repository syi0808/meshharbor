//! Keeps one GeoSAM2 worker alive between the clicks on the views of a model, so
//! that a click is answered in a moment instead of after loading the model again.

use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, Stdio},
    sync::{Arc, Condvar, Mutex, MutexGuard, mpsc},
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

use crate::{
    CoreError, CoreResult,
    backend::ManagedRuntime,
    job_execution::{lead_group, stop_child},
};

/// How long the model stays in memory after the last click.
const IDLE_LIMIT: Duration = Duration::from_secs(120);
/// Includes starting the worker, which reads the model from disk.
const PREVIEW_LIMIT: Duration = Duration::from_secs(180);
const POLL: Duration = Duration::from_millis(50);

pub(crate) struct RepartSession(Arc<Shared>);

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    idle_limit: Duration,
}

#[derive(Default)]
struct State {
    /// The worker while nothing uses it, and since when.
    idle: Option<(Worker, Instant)>,
    /// Whether a preview is running. The others wait for it.
    previewing: bool,
    /// The number of previews so far. A preview gives up when it grows.
    latest: u64,
    /// The running jobs that need the accelerator. They allow no previews.
    jobs: usize,
    /// Whether the running preview has to stop for a job.
    evict: bool,
    /// Whether a thread is waiting to end the idle worker.
    watched: bool,
}

/// The right to use the accelerator, and the worker if there is one.
pub(crate) struct Turn<'a> {
    shared: &'a Arc<Shared>,
    is_job: bool,
    worker: Option<Worker>,
}

impl Default for RepartSession {
    fn default() -> Self {
        Self::with_idle_limit(IDLE_LIMIT)
    }
}

impl RepartSession {
    fn with_idle_limit(idle_limit: Duration) -> Self {
        Self(Arc::new(Shared {
            state: Mutex::default(),
            changed: Condvar::new(),
            idle_limit,
        }))
    }

    /// Ask for the mask of a selection. Only the latest of the previews that
    /// wait for their turn gets one.
    pub(crate) fn preview(&self, runtime: &ManagedRuntime, selection: &Value) -> CoreResult<Value> {
        let mut turn = self.0.preview_turn()?;
        let shared = turn.shared;
        let keep_going = || match shared.lock().evict {
            true => Err(busy()),
            false => Ok(()),
        };
        let request = json!({"preview": selection});
        if let Some(answer) = turn.ask(runtime, &request, PREVIEW_LIMIT, keep_going)? {
            return Ok(answer);
        }
        turn.worker = Some(Worker::start(runtime)?);
        turn.ask(runtime, &request, PREVIEW_LIMIT, keep_going)?
            .ok_or_else(|| {
                CoreError::OperationUnavailable(
                    "GeoSAM2 stopped unexpectedly. The log of the MeshHarbor server has its last messages."
                        .into(),
                )
            })
    }

    /// Free the accelerator for a job, and refuse previews until it is done.
    pub(crate) fn make_way(&self) -> Turn<'_> {
        self.0.job_turn(true)
    }

    /// Like [`Self::make_way`], for a job that can use the worker itself.
    pub(crate) fn take_over(&self) -> Turn<'_> {
        self.0.job_turn(false)
    }

    pub(crate) fn stop(&self) {
        drop(self.make_way());
    }
}

impl Drop for RepartSession {
    fn drop(&mut self) {
        let unused = self.0.lock().idle.take();
        self.0.changed.notify_all();
        drop(unused);
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("repart session mutex poisoned")
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait(state)
            .expect("repart session mutex poisoned")
    }

    fn preview_turn(self: &Arc<Self>) -> CoreResult<Turn<'_>> {
        let mut state = self.lock();
        state.latest += 1;
        let number = state.latest;
        self.changed.notify_all();
        loop {
            if state.jobs > 0 {
                return Err(busy());
            }
            if state.latest != number {
                return Err(CoreError::Conflict(
                    "A newer click replaced this preview.".into(),
                ));
            }
            if !state.previewing {
                break;
            }
            state = self.wait(state);
        }
        state.previewing = true;
        Ok(Turn {
            shared: self,
            is_job: false,
            worker: state.idle.take().map(|(worker, _)| worker),
        })
    }

    fn job_turn(self: &Arc<Self>, evict: bool) -> Turn<'_> {
        let mut state = self.lock();
        state.jobs += 1;
        state.evict |= evict;
        self.changed.notify_all();
        while state.previewing {
            state = self.wait(state);
        }
        state.evict = false;
        let worker = state.idle.take().map(|(worker, _)| worker);
        drop(state);
        Turn {
            shared: self,
            is_job: true,
            worker: worker.filter(|_| !evict),
        }
    }

    /// End the worker when nothing has used it for a while.
    fn watch(self: &Arc<Self>, state: &mut State) {
        if std::mem::replace(&mut state.watched, true) {
            return;
        }
        let shared = self.clone();
        thread::spawn(move || {
            let mut state = shared.lock();
            while let Some((_, since)) = &state.idle {
                let left = shared.idle_limit.saturating_sub(since.elapsed());
                if left.is_zero() {
                    break;
                }
                state = shared
                    .changed
                    .wait_timeout(state, left)
                    .expect("repart session mutex poisoned")
                    .0;
            }
            state.watched = false;
            let unused = state.idle.take();
            drop(state);
            drop(unused);
        });
    }
}

impl Turn<'_> {
    /// Ask the worker, if there is one for this runtime. Without an answer it is
    /// ended, and `None` means that there was none or that it had ended itself.
    pub(crate) fn ask(
        &mut self,
        runtime: &ManagedRuntime,
        request: &Value,
        limit: Duration,
        keep_going: impl FnMut() -> CoreResult<()>,
    ) -> CoreResult<Option<Value>> {
        let Some(mut worker) = self
            .worker
            .take()
            .filter(|worker| worker.source == runtime.source())
        else {
            return Ok(None);
        };
        let answer = worker.ask(request, limit, keep_going)?;
        if answer.is_some() {
            self.worker = Some(worker);
        }
        Ok(answer)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        if self.is_job {
            state.jobs -= 1;
        } else {
            state.previewing = false;
        }
        let mut worker = self.worker.take();
        // A job that waits for a preview to end can use its worker.
        if !state.evict
            && (state.jobs == 0 || !self.is_job)
            && let Some(worker) = worker.take()
        {
            state.idle = Some((worker, Instant::now()));
            self.shared.watch(&mut state);
        }
        self.shared.changed.notify_all();
        drop(state);
        drop(worker);
    }
}

fn busy() -> CoreError {
    CoreError::Conflict(
        "A job is using the GPU. The preview works again when it has finished.".into(),
    )
}

/// A `worker.py --serve`. It ends when it is dropped, or when the engine does,
/// because its standard input closes then.
struct Worker {
    child: Child,
    answers: mpsc::Receiver<String>,
    /// The code it runs, which names the backend and its version.
    source: PathBuf,
}

impl Worker {
    fn start(runtime: &ManagedRuntime) -> CoreResult<Self> {
        let mut command = runtime.worker(&runtime.source())?;
        command
            .arg(runtime.backend.id)
            .arg("--checkpoint")
            .arg(runtime.geosam2_checkpoint())
            .arg("--serve")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        lead_group(&mut command);
        let mut child = command.spawn()?;
        let output = child.stdout.take().expect("piped stdout");
        let (sender, answers) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(Result::ok) {
                if sender.send(line).is_err() {
                    return;
                }
            }
        });
        Ok(Self {
            child,
            answers,
            source: runtime.source(),
        })
    }

    fn ask(
        &mut self,
        request: &Value,
        limit: Duration,
        mut keep_going: impl FnMut() -> CoreResult<()>,
    ) -> CoreResult<Option<Value>> {
        let requests = self.child.stdin.as_mut().expect("piped stdin");
        if writeln!(requests, "{request}").is_err() {
            return Ok(None);
        }
        let started = Instant::now();
        loop {
            keep_going()?;
            match self.answers.recv_timeout(POLL) {
                Ok(line) => return Ok(Some(serde_json::from_str(&line)?)),
                Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
                Err(mpsc::RecvTimeoutError::Timeout) if started.elapsed() < limit => {}
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    return Err(CoreError::OperationUnavailable(
                        "GeoSAM2 did not answer in time.".into(),
                    ));
                }
            }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = stop_child(&mut self.child);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs;

    use super::*;
    use crate::{
        backend::{Backend, Family, testing::install_fake},
        model_storage::StagedDirectory,
    };

    /// Answers every request with the number of the worker. View 1 waits for a
    /// file, and view 2 ends the worker.
    const WORKER: &str = r#"
echo start >> "$HOME/log"
number=$(grep -c start "$HOME/log")
while read -r request; do
  echo "$request" >> "$HOME/log"
  case "$request" in
    *'"view":1'*) while ! [ -e "$HOME/go" ]; do sleep 0.02; done ;;
    *'"view":2'*) exit 1 ;;
  esac
  echo "{\"worker\": $number}"
done
"#;

    struct Fixture {
        session: RepartSession,
        runtime: ManagedRuntime,
        _root: StagedDirectory,
    }

    impl Fixture {
        fn new(idle_limit: Duration) -> Self {
            let root = StagedDirectory::create(&std::env::temp_dir(), "repart session ").unwrap();
            let backend = Backend::of(Family::GeoSam2, crate::Accelerator::default_for_host());
            Self {
                session: RepartSession::with_idle_limit(idle_limit),
                runtime: install_fake(&root.0, backend, WORKER),
                _root: root,
            }
        }

        fn preview(&self, view: u32) -> CoreResult<u64> {
            let answer = self
                .session
                .preview(&self.runtime, &json!({"view": view}))?;
            Ok(answer["worker"].as_u64().unwrap())
        }

        /// How often the worker's log has this text.
        fn logged(&self, text: &str) -> usize {
            let log = fs::read_to_string(self.runtime.home().join("log")).unwrap_or_default();
            log.matches(text).count()
        }

        fn let_view_1_go(&self) {
            fs::write(self.runtime.home().join("go"), "").unwrap();
        }

        fn has_worker(&self) -> bool {
            self.session.0.lock().idle.is_some()
        }
    }

    fn until(condition: impl Fn() -> bool) {
        let started = Instant::now();
        while !condition() {
            assert!(started.elapsed() < Duration::from_secs(20), "timed out");
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn refused(result: CoreResult<u64>, reason: &str) {
        match result {
            Err(CoreError::Conflict(message)) => assert!(message.contains(reason), "{message}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn one_worker_answers_until_it_is_idle_for_too_long() {
        let fixture = Fixture::new(Duration::from_millis(300));
        assert_eq!(fixture.preview(0).unwrap(), 1);
        assert_eq!(fixture.preview(0).unwrap(), 1);
        until(|| !fixture.has_worker());
        assert_eq!(fixture.preview(0).unwrap(), 2);
        fixture.session.stop();
        assert!(!fixture.has_worker());
        assert_eq!(fixture.preview(0).unwrap(), 3);
    }

    #[test]
    fn a_worker_that_ended_is_replaced_once() {
        let fixture = Fixture::new(IDLE_LIMIT);
        assert_eq!(fixture.preview(0).unwrap(), 1);
        // Both the old worker and its replacement end at this view.
        assert!(matches!(
            fixture.preview(2),
            Err(CoreError::OperationUnavailable(message)) if message.contains("stopped unexpectedly")
        ));
        assert_eq!(fixture.logged("start"), 2);
        assert_eq!(fixture.preview(0).unwrap(), 3);
    }

    #[test]
    fn only_the_newest_click_waits_for_a_running_preview() {
        let fixture = Fixture::new(IDLE_LIMIT);
        thread::scope(|scope| {
            let first = scope.spawn(|| fixture.preview(1));
            until(|| fixture.logged("\"view\"") == 1);
            let second = scope.spawn(|| fixture.preview(3));
            until(|| fixture.session.0.lock().latest == 2);
            let third = scope.spawn(|| fixture.preview(4));
            // The first one is still running.
            refused(second.join().unwrap(), "newer click");
            assert_eq!(fixture.logged("\"view\""), 1);
            fixture.let_view_1_go();
            assert_eq!(first.join().unwrap().unwrap(), 1);
            assert_eq!(third.join().unwrap().unwrap(), 1);
        });
        assert_eq!(fixture.logged("\"view\""), 2);
    }

    #[test]
    fn a_job_that_needs_the_accelerator_ends_the_worker() {
        let fixture = Fixture::new(IDLE_LIMIT);
        thread::scope(|scope| {
            let running = scope.spawn(|| fixture.preview(1));
            until(|| fixture.logged("\"view\"") == 1);
            let job = fixture.session.make_way();
            refused(running.join().unwrap(), "using the GPU");
            assert!(job.worker.is_none() && !fixture.has_worker());
            refused(fixture.preview(0), "using the GPU");
        });
        assert_eq!(fixture.preview(0).unwrap(), 2);
    }

    #[test]
    fn a_separation_waits_for_the_preview_and_uses_its_worker() {
        let fixture = Fixture::new(IDLE_LIMIT);
        let ask = |turn: &mut Turn<'_>, view: u32, keep_going: fn() -> CoreResult<()>| {
            let request = json!({"view": view});
            turn.ask(&fixture.runtime, &request, PREVIEW_LIMIT, keep_going)
        };
        thread::scope(|scope| {
            let running = scope.spawn(|| fixture.preview(1));
            until(|| fixture.logged("\"view\"") == 1);
            let separation = scope.spawn(|| {
                let mut turn = fixture.session.take_over();
                refused(fixture.preview(0), "using the GPU");
                ask(&mut turn, 3, || Ok(())).unwrap().unwrap()["worker"].as_u64()
            });
            until(|| fixture.session.0.lock().jobs == 1);
            fixture.let_view_1_go();
            assert_eq!(running.join().unwrap().unwrap(), 1);
            assert_eq!(separation.join().unwrap(), Some(1));
        });
        assert_eq!(fixture.preview(0).unwrap(), 1);

        // A cancelled job must not leave a worker that is still at work.
        fs::remove_file(fixture.runtime.home().join("go")).unwrap();
        let mut turn = fixture.session.take_over();
        let cancelled = ask(&mut turn, 1, || Err(CoreError::Cancelled));
        assert!(matches!(cancelled, Err(CoreError::Cancelled)));
        assert!(ask(&mut turn, 0, || Ok(())).unwrap().is_none());
        drop(turn);
        assert!(!fixture.has_worker());
    }

    #[test]
    fn a_worker_that_does_not_answer_is_ended() {
        let fixture = Fixture::new(IDLE_LIMIT);
        fixture.preview(0).unwrap();
        let mut turn = fixture.session.take_over();
        let limit = Duration::from_millis(100);
        let request = json!({"view": 1});
        assert!(matches!(
            turn.ask(&fixture.runtime, &request, limit, || Ok(())),
            Err(CoreError::OperationUnavailable(message)) if message.contains("in time")
        ));
        assert!(turn.worker.is_none());
    }

    #[test]
    fn a_worker_ends_with_the_engine() {
        let fixture = Fixture::new(IDLE_LIMIT);
        let mut worker = Worker::start(&fixture.runtime).unwrap();
        // Closing the input is all that happens when the engine is killed.
        drop(worker.child.stdin.take());
        assert!(worker.child.wait().unwrap().success());
    }
}
