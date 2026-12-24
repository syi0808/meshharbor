use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};

use meshharbor_core::{
    Accelerator, AccessState, AccountState, HuggingFaceAccess, HuggingFaceConnection,
    HuggingFaceStatus as Status, RuntimeDoctor,
};
use tokio::{sync::Notify, task};

const REFRESH_INTERVAL: Duration = Duration::from_secs(60);

const CHECKING: Status = Status {
    account: AccountState::Checking,
    model_access: AccessState::Checking,
};
const NOT_CONNECTED: Status = Status {
    account: AccountState::NotConnected,
    model_access: AccessState::NotConnected,
};

/// The account of each accelerator, and a number that changes when it is replaced.
#[derive(Clone)]
pub(crate) struct HuggingFaceStatuses(Arc<Mutex<[(Status, u64); 2]>>, Arc<Notify>);

impl Default for HuggingFaceStatuses {
    fn default() -> Self {
        Self(Arc::new(Mutex::new([(CHECKING, 0); 2])), Arc::default())
    }
}

impl HuggingFaceStatuses {
    pub(crate) fn start(&self, root: &Path) {
        let statuses = self.clone();
        let root = root.to_path_buf();
        task::spawn(refresh_on_demand(
            self.1.clone(),
            REFRESH_INTERVAL,
            move || {
                for account in Accelerator::ALL {
                    statuses.refresh(&root, account);
                }
            },
        ));
    }

    pub(crate) fn decorate(&self, runtime: &mut RuntimeDoctor) {
        // Wakes the checker only if it is idle and the last result has expired.
        self.1.notify_waiters();
        let statuses = self.0.lock().expect("Hugging Face status mutex poisoned");
        for backend in &mut runtime.model_backends {
            backend.huggingface = Some(statuses[backend.accelerator as usize].0);
        }
    }

    fn refresh(&self, root: &Path, account: Accelerator) {
        let revision =
            self.0.lock().expect("Hugging Face status mutex poisoned")[account as usize].1;
        let status = if account.has_token(root) {
            let connection = account.huggingface_connection(root, None);
            account_status(root, account, connection.as_ref().ok())
        } else {
            NOT_CONNECTED
        };
        let mut statuses = self.0.lock().expect("Hugging Face status mutex poisoned");
        if statuses[account as usize].1 == revision {
            statuses[account as usize].0 = status;
        }
    }

    pub(crate) fn disconnected(&self, account: Accelerator) {
        self.replace(account, NOT_CONNECTED);
    }

    pub(crate) fn signed_in(&self, root: &Path, account: Accelerator) {
        let revision = self.replace(
            account,
            Status {
                account: AccountState::Connected,
                model_access: AccessState::Checking,
            },
        );
        let statuses = self.clone();
        let root = root.to_path_buf();
        task::spawn_blocking(move || {
            let access = account.huggingface_model_access(&root);
            let mut statuses = statuses
                .0
                .lock()
                .expect("Hugging Face status mutex poisoned");
            let (cached, current_revision) = &mut statuses[account as usize];
            if *current_revision == revision {
                cached.model_access = access_state(access.as_ref().ok());
            }
        });
    }

    pub(crate) fn record_account(
        &self,
        root: &Path,
        account: Accelerator,
        connection: Option<&HuggingFaceConnection>,
    ) {
        self.replace(account, account_status(root, account, connection));
    }

    fn replace(&self, account: Accelerator, status: Status) -> u64 {
        let mut statuses = self.0.lock().expect("Hugging Face status mutex poisoned");
        let (cached, revision) = &mut statuses[account as usize];
        *cached = status;
        *revision += 1;
        *revision
    }

    pub(crate) fn record_access(&self, account: Accelerator, access: Option<&HuggingFaceAccess>) {
        let mut statuses = self.0.lock().expect("Hugging Face status mutex poisoned");
        let (cached, revision) = &mut statuses[account as usize];
        cached.model_access = access_state(access);
        *revision += 1;
    }
}

/// Each check starts Python and contacts Hugging Face. Check once at startup,
/// then only while a client is reading the result, and never more than once per
/// interval. An idle server makes no requests.
async fn refresh_on_demand(
    requested: Arc<Notify>,
    interval: Duration,
    check: impl Fn() + Clone + Send + 'static,
) {
    loop {
        let _ = task::spawn_blocking(check.clone()).await;
        tokio::time::sleep(interval).await;
        requested.notified().await;
    }
}

fn account_status(
    root: &Path,
    account: Accelerator,
    connection: Option<&HuggingFaceConnection>,
) -> Status {
    match connection {
        Some(HuggingFaceConnection::Connected) => Status {
            account: AccountState::Connected,
            model_access: access_state(account.huggingface_model_access(root).as_ref().ok()),
        },
        Some(HuggingFaceConnection::NotConnected) => NOT_CONNECTED,
        Some(HuggingFaceConnection::InvalidToken) => Status {
            account: AccountState::InvalidToken,
            model_access: AccessState::NotConnected,
        },
        None => Status {
            account: AccountState::Unavailable,
            model_access: AccessState::Unavailable,
        },
    }
}

fn access_state(access: Option<&HuggingFaceAccess>) -> AccessState {
    match access {
        Some(HuggingFaceAccess::Verified) => AccessState::Verified,
        Some(HuggingFaceAccess::AccessDenied) => AccessState::AccessDenied,
        Some(HuggingFaceAccess::NotConnected) => AccessState::NotConnected,
        None => AccessState::Unavailable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn checks_stop_while_nobody_reads_the_status() {
        let requested = Arc::new(Notify::new());
        let checks = Arc::new(AtomicUsize::new(0));
        let count = checks.clone();
        let worker = tokio::spawn(refresh_on_demand(
            requested.clone(),
            Duration::from_millis(20),
            move || {
                count.fetch_add(1, Ordering::Relaxed);
            },
        ));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(checks.load(Ordering::Relaxed), 1, "only the startup check");
        for _ in 0..5 {
            requested.notify_waiters();
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(checks.load(Ordering::Relaxed), 2, "reads share one check");
        worker.abort();
    }
}
