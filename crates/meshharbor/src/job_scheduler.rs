use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use meshharbor_core::{CoreError, Job, JobState, Store, is_generation_operation};
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError, watch};

// Only a small, bounded CPU edit and a local inference can overlap.
// Every edit still takes the edit permit, preserving per-model ordering.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Work {
    Cloud,
    Inference,
    SmallEdit,
    Exclusive,
}

impl Work {
    fn conflicts(self, earlier: Self) -> bool {
        !matches!(
            (self, earlier),
            (Self::Inference, Self::SmallEdit) | (Self::SmallEdit, Self::Inference)
        )
    }

    fn edit(operation: &str, source: &meshharbor_core::Asset) -> Self {
        if matches!(
            operation,
            "mesh.cleanup" | "mesh.simplify" | "render.optimize" | "mesh.compress"
        ) && source.byte_size <= 4 * 1024 * 1024
            && matches!(source.metadata["triangles"].as_u64(), Some(1..=50_000))
            && matches!(source.metadata["primitive_count"].as_u64(), Some(1..=32))
        {
            Self::SmallEdit
        } else {
            Self::Exclusive
        }
    }
}

type Permit = (OwnedSemaphorePermit, Option<OwnedSemaphorePermit>);

struct PendingJob {
    id: String,
    work: Work,
}

#[derive(Default)]
struct Queue {
    closed: bool,
    local: VecDeque<PendingJob>,
    cloud: VecDeque<PendingJob>,
}

impl Queue {
    fn generation_ids(&self) -> Vec<String> {
        self.local
            .iter()
            .chain(&self.cloud)
            .filter(|item| matches!(item.work, Work::Inference | Work::Cloud))
            .map(|item| item.id.clone())
            .collect()
    }
}

pub(crate) struct JobScheduler {
    cloud_slot: Arc<Semaphore>,
    slot: Arc<Semaphore>,
    edit_slot: Arc<Semaphore>,
    queue: Mutex<Queue>,
    changes: watch::Sender<()>,
    owner: Option<String>,
}

impl Default for JobScheduler {
    fn default() -> Self {
        Self {
            cloud_slot: Arc::new(Semaphore::new(1)),
            slot: Arc::new(Semaphore::new(1)),
            edit_slot: Arc::new(Semaphore::new(1)),
            queue: Mutex::new(Queue::default()),
            changes: watch::channel(()).0,
            owner: None,
        }
    }
}

impl JobScheduler {
    pub(crate) fn owned(owner: String) -> Self {
        Self {
            owner: Some(owner),
            ..Self::default()
        }
    }

    pub(crate) fn stop(&self, store: &Store) -> Result<(), CoreError> {
        let mut queue = self.queue.lock().expect("job queue mutex poisoned");
        queue.closed = true;
        if let Some(owner) = &self.owner {
            store.stop_service_jobs(owner)?;
        }
        queue.local.clear();
        queue.cloud.clear();
        self.changes.send_replace(());
        Ok(())
    }

    pub(crate) async fn drain(&self) {
        let _local = self.slot.acquire().await.expect("job semaphore open");
        let _edit = self.edit_slot.acquire().await.expect("edit semaphore open");
        let _cloud = self
            .cloud_slot
            .acquire()
            .await
            .expect("cloud semaphore open");
    }

    // Exclusive operations and shutdown acquire permits in the same order.
    fn slots(&self, work: Work) -> (&Arc<Semaphore>, Option<&Arc<Semaphore>>) {
        match work {
            Work::Cloud => (&self.cloud_slot, None),
            Work::Inference => (&self.slot, None),
            Work::SmallEdit => (&self.edit_slot, None),
            Work::Exclusive => (&self.slot, Some(&self.edit_slot)),
        }
    }

    fn reserve(&self, work: Work) -> Result<Permit, TryAcquireError> {
        let (first, second) = self.slots(work);
        Ok((
            first.clone().try_acquire_owned()?,
            second.map(|s| s.clone().try_acquire_owned()).transpose()?,
        ))
    }

    pub(crate) fn submit_mesh(
        &self,
        store: &Store,
        operation: &str,
        source: &meshharbor_core::Asset,
        parameters: &Value,
    ) -> Result<(Job, Option<Permit>), CoreError> {
        self.submit_work(
            store,
            operation,
            Some(&source.id),
            parameters,
            Work::edit(operation, source),
        )
    }

    pub(crate) fn submit(
        &self,
        store: &Store,
        operation: &str,
        asset_id: Option<&str>,
        parameters: &Value,
    ) -> Result<(Job, Option<Permit>), CoreError> {
        // Only server-prepared hosted jobs carry a provider.
        let work = if !is_generation_operation(operation) {
            Work::Exclusive
        } else if parameters["provider"].is_string() {
            Work::Cloud
        } else {
            Work::Inference
        };
        self.submit_work(store, operation, asset_id, parameters, work)
    }

    fn submit_work(
        &self,
        store: &Store,
        operation: &str,
        asset_id: Option<&str>,
        parameters: &Value,
        work: Work,
    ) -> Result<(Job, Option<Permit>), CoreError> {
        let mut queue = self.queue.lock().expect("job queue mutex poisoned");
        if queue.closed {
            return Err(CoreError::Conflict("MeshHarbor is shutting down.".into()));
        }
        let owner = self.owner.as_deref();
        let pending = if work == Work::Cloud {
            &mut queue.cloud
        } else {
            &mut queue.local
        };
        if !pending.iter().any(|item| work.conflicts(item.work))
            && let Ok(permit) = self.reserve(work)
        {
            return Ok((
                store.create_owned_job(operation, asset_id, parameters, true, owner)?,
                Some(permit),
            ));
        }
        let job = store.create_owned_job(operation, asset_id, parameters, false, owner)?;
        pending.push_back(PendingJob {
            id: job.id.clone(),
            work,
        });
        self.changes.send_replace(());
        Ok((job, None))
    }

    pub(crate) async fn start(
        &self,
        store: &Store,
        id: &str,
        reserved: Option<Permit>,
    ) -> Option<Permit> {
        if reserved.is_some() {
            return reserved;
        }
        let permit = self.acquire(id).await?;
        if let Err(error) = store.update_job(id, JobState::Running, 5, None, None) {
            if let Err(error) = store.finish_job(id, Err(error)) {
                eprintln!("Could not finalize unclaimed job {id}: {error}");
            }
            return None;
        }
        Some(permit)
    }

    #[cfg(test)]
    pub(crate) fn enqueue(&self, id: &str, operation: &str) {
        self.queue
            .lock()
            .expect("job queue mutex poisoned")
            .local
            .push_back(PendingJob {
                id: id.into(),
                work: if is_generation_operation(operation) {
                    Work::Inference
                } else {
                    Work::Exclusive
                },
            });
        self.changes.send_replace(());
    }

    pub(crate) fn remove(&self, id: &str) {
        let mut queue = self.queue.lock().expect("job queue mutex poisoned");
        queue.local.retain(|item| item.id != id);
        queue.cloud.retain(|item| item.id != id);
        self.changes.send_replace(());
    }

    pub(crate) async fn acquire(&self, id: &str) -> Option<Permit> {
        let mut changes = self.changes.subscribe();
        loop {
            let ready = {
                let queue = self.queue.lock().expect("job queue mutex poisoned");
                let (pending, position) =
                    if let Some(i) = queue.local.iter().position(|job| job.id == id) {
                        (&queue.local, i)
                    } else {
                        (
                            &queue.cloud,
                            queue.cloud.iter().position(|job| job.id == id)?,
                        )
                    };
                let work = pending[position].work;
                (!pending
                    .iter()
                    .take(position)
                    .any(|item| work.conflicts(item.work)))
                .then_some(work)
            };
            let Some(work) = ready else {
                changes.changed().await.ok()?;
                continue;
            };
            let (first, second) = self.slots(work);
            let permit = tokio::select! {
                _ = changes.changed() => continue,
                permit = async {
                    let first = first.clone().acquire_owned().await.ok()?;
                    let second = match second {
                        Some(slot) => Some(slot.clone().acquire_owned().await.ok()?),
                        None => None,
                    };
                    Some((first, second))
                } => permit?,
            };
            // Recheck eligibility after cancellation, reordering or shutdown.
            let mut queue = self.queue.lock().expect("job queue mutex poisoned");
            let pending = if work == Work::Cloud {
                &mut queue.cloud
            } else {
                &mut queue.local
            };
            if let Some(index) = pending.iter().position(|item| work.conflicts(item.work))
                && pending[index].id == id
            {
                pending.remove(index);
                self.changes.send_replace(());
                return Some(permit);
            }
        }
    }

    pub(crate) fn try_acquire_owned(&self) -> Result<Permit, TryAcquireError> {
        let queue = self.queue.lock().expect("job queue mutex poisoned");
        if queue.closed {
            return Err(TryAcquireError::Closed);
        }
        if !queue.local.is_empty() {
            return Err(TryAcquireError::NoPermits);
        }
        self.reserve(Work::Exclusive)
    }

    pub(crate) fn generation_queue(&self) -> Vec<String> {
        let queue = self.queue.lock().expect("job queue mutex poisoned");
        queue.generation_ids()
    }

    pub(crate) fn swap_generation(&self, id: &str, other: &str) -> Result<Vec<String>, CoreError> {
        let mut queue = self.queue.lock().expect("job queue mutex poisoned");
        let pending = if queue.cloud.iter().any(|job| job.id == id) {
            &mut queue.cloud
        } else {
            &mut queue.local
        };
        let mut previous = None;
        for (index, item) in pending
            .iter()
            .enumerate()
            .filter(|(_, item)| matches!(item.work, Work::Inference | Work::Cloud))
        {
            if let Some((previous_index, previous_id)) = previous
                && ((item.id == id && previous_id == other)
                    || (item.id == other && previous_id == id))
            {
                pending.swap(previous_index, index);
                self.changes.send_replace(());
                return Ok(queue.generation_ids());
            }
            previous = Some((index, item.id.as_str()));
        }
        Err(CoreError::Conflict(
            "The generation queue changed. Refresh and try again.".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn small_edits_pass_inference_but_not_other_edits_or_setup() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::open(root.path()).unwrap();
        let scheduler = JobScheduler::owned("test".into());
        let params = serde_json::json!({});
        let mut asset = store
            .import_asset("tiny.glb", &crate::tests::minimal_triangle_glb())
            .unwrap();
        assert!(Work::edit("mesh.cleanup", &asset) == Work::SmallEdit);
        for operation in [
            "mesh.voxel_remesh",
            "uv.unwrap",
            "mesh.retopology",
            meshharbor_core::LATO2_OPERATION,
        ] {
            assert!(Work::edit(operation, &asset) == Work::Exclusive);
        }
        let (_, gpu) = scheduler
            .submit(&store, "model.generate", None, &params)
            .unwrap();
        let (later, waiting) = scheduler
            .submit(&store, "model.generate", None, &params)
            .unwrap();
        assert!(gpu.is_some() && waiting.is_none());
        let edit = || {
            scheduler
                .submit_mesh(&store, "mesh.cleanup", &asset, &params)
                .unwrap()
        };
        let (running, small) = edit();
        assert_eq!(running.state, JobState::Running);
        let (queued, reserved) = edit();
        assert!(reserved.is_none());
        drop(small);
        let small = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            scheduler.start(&store, &queued.id, reserved),
        )
        .await
        .unwrap()
        .unwrap();
        let (setup, reserved) = scheduler
            .submit(&store, "runtime.models.install", None, &params)
            .unwrap();
        assert!(reserved.is_none());
        drop(gpu);
        let next = scheduler.start(&store, &later.id, waiting).await.unwrap();
        drop(next);
        drop(small);
        let (blocked, slot) = edit();
        assert!(slot.is_none());
        let setup = scheduler.start(&store, &setup.id, reserved).await.unwrap();
        scheduler.remove(&blocked.id);
        assert!(scheduler.acquire(&blocked.id).await.is_none());
        drop(setup);
        asset.metadata["triangles"] = serde_json::json!(50_001);
        assert!(Work::edit("mesh.cleanup", &asset) == Work::Exclusive);
        asset.metadata["triangles"] = serde_json::json!(2);
        asset.byte_size = 4 * 1024 * 1024 + 1;
        assert!(Work::edit("mesh.cleanup", &asset) == Work::Exclusive);
    }

    #[tokio::test]
    async fn cloud_waits_do_not_block_local_work_and_drain_waits_for_both() {
        let root = tempfile::tempdir().unwrap();
        let store = Store::open(root.path()).unwrap();
        let scheduler = JobScheduler::owned("test".into());
        let submit = |parameters| {
            scheduler
                .submit(&store, "model.generate", None, &parameters)
                .unwrap()
        };
        let cloud = serde_json::json!({"provider":"meshy"});
        let (running, first) = submit(cloud.clone());
        let (waiting, second) = submit(cloud);
        assert!(first.is_some() && second.is_none());
        let (_, local) = scheduler
            .submit(&store, "mesh.cleanup", None, &serde_json::json!({}))
            .unwrap();
        assert!(local.is_some());
        let (next, reserved) = submit(serde_json::json!({}));
        assert!(reserved.is_none());
        assert!(scheduler.swap_generation(&next.id, &waiting.id).is_err());
        drop(local);
        let local = scheduler.start(&store, &next.id, reserved).await.unwrap();
        scheduler.stop(&store).unwrap();
        assert_eq!(
            store.get_job(&running.id).unwrap().unwrap().state,
            JobState::Cancelling
        );
        assert_eq!(
            store.get_job(&waiting.id).unwrap().unwrap().state,
            JobState::Cancelled
        );
        assert!(scheduler.start(&store, &waiting.id, second).await.is_none());
        drop(local);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), scheduler.drain())
                .await
                .is_err()
        );
        drop(first);
        scheduler.drain().await;
    }

    #[tokio::test]
    async fn only_jobs_that_wait_for_the_slot_are_queued() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-scheduler-{}", uuid::Uuid::new_v4()));
        let store = Store::open(&root).unwrap();
        let scheduler = JobScheduler::default();
        let submit = || {
            scheduler
                .submit(&store, "model.generate", None, &serde_json::json!({}))
                .unwrap()
        };
        let (first, first_slot) = submit();
        assert_eq!(first.state, JobState::Running);
        assert!(first_slot.is_some());
        assert!(scheduler.generation_queue().is_empty());
        let (second, second_slot) = submit();
        assert_eq!(second.state, JobState::Queued);
        assert!(second.started_at.is_none());
        assert!(second_slot.is_none());
        drop(first_slot);
        let (third, third_slot) = submit();
        assert_eq!(third.state, JobState::Queued);
        assert!(third_slot.is_none());
        assert_eq!(
            scheduler.generation_queue(),
            [second.id.clone(), third.id.clone()]
        );
        let second_permit = scheduler
            .start(&store, &second.id, second_slot)
            .await
            .unwrap();
        let states = store
            .job_steps(&second.id)
            .unwrap()
            .into_iter()
            .map(|step| step.state)
            .collect::<Vec<_>>();
        assert_eq!(states, [JobState::Queued, JobState::Running]);
        drop(second_permit);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn reordering_changes_worker_order_without_moving_other_operations() {
        let scheduler = Arc::new(JobScheduler::default());
        let busy = scheduler.try_acquire_owned().unwrap();
        scheduler.enqueue("first", "image.generate");
        scheduler.enqueue("mesh", "mesh.cleanup");
        scheduler.enqueue("second", "model.generate");
        let claim = |id| {
            let scheduler = scheduler.clone();
            tokio::spawn(async move { scheduler.acquire(id).await.unwrap() })
        };
        let first = claim("first");
        let mesh = claim("mesh");
        let second = claim("second");
        tokio::task::yield_now().await;
        assert!(scheduler.swap_generation("first", "mesh").is_err());
        assert_eq!(
            scheduler.swap_generation("first", "second").unwrap(),
            ["second", "first"]
        );
        drop(busy);
        let permit = tokio::time::timeout(std::time::Duration::from_secs(2), second)
            .await
            .unwrap()
            .unwrap();
        assert!(scheduler.swap_generation("first", "second").is_err());
        assert!(!first.is_finished());
        drop(permit);
        let permit = tokio::time::timeout(std::time::Duration::from_secs(2), mesh)
            .await
            .unwrap()
            .unwrap();
        assert!(!first.is_finished());
        drop(permit);
        drop(
            tokio::time::timeout(std::time::Duration::from_secs(2), first)
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(scheduler.generation_queue().is_empty());
    }

    #[tokio::test]
    async fn removing_a_waiting_job_releases_the_next_job() {
        let scheduler = Arc::new(JobScheduler::default());
        let busy = scheduler.try_acquire_owned().unwrap();
        scheduler.enqueue("cancelled", "image.generate");
        scheduler.enqueue("next", "image.generate");
        let cancelled = {
            let scheduler = scheduler.clone();
            tokio::spawn(async move { scheduler.acquire("cancelled").await })
        };
        scheduler.remove("cancelled");
        assert!(cancelled.await.unwrap().is_none());
        assert_eq!(scheduler.generation_queue(), ["next"]);
        drop(busy);
        drop(scheduler.acquire("next").await.unwrap());
    }
}
