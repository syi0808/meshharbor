use std::{
    io::{self, Read, Write},
    process::{Child, Command, ExitStatus, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use crate::{CoreError, CoreResult, JobState, Store};

const LOG_TAIL_BYTES: usize = 16 * 1024;
const LOG_SAVE_INTERVAL: Duration = Duration::from_millis(250);
/// Chunks a command may write ahead of the log before it has to wait.
const PIPE_BACKLOG: usize = 16;
const SHORTEST_POLL: Duration = Duration::from_millis(10);
const LONGEST_POLL: Duration = Duration::from_millis(100);
/// How long processes a finished command left behind may keep its output open.
const LEFTOVER_GRACE: Duration = Duration::from_secs(2);
/// How long to wait for the last output of a process group that was killed.
const KILLED_GRACE: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Default)]
pub(crate) struct JobExecution<'a>(Option<(&'a Store, &'a str)>, Option<Duration>);

#[derive(Clone, Copy)]
struct CommandTrace<'a> {
    store: &'a Store,
    id: i64,
}

/// How a supervised command ended, with the captured end of its standard output.
pub(crate) struct CommandOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Probe {
    Passed(String),
    Failed,
    TimedOut,
}

/// Receives captured standard output while the command runs.
pub(crate) type OutputObserver<'o> = &'o mut dyn FnMut(&[u8]) -> CoreResult<()>;

pub(crate) struct AssetJob<'a> {
    pub id: &'a str,
    pub result: serde_json::Value,
}

impl<'a> JobExecution<'a> {
    pub(crate) fn for_job(store: &'a Store, id: &'a str) -> Self {
        Self(Some((store, id)), None)
    }

    pub(crate) fn with_timeout(mut self, timeout: Duration) -> Self {
        self.1 = Some(timeout);
        self
    }

    pub(crate) fn is_tracked(self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn output_hint(self) -> &'static str {
        if self.is_tracked() {
            "See the job's command logs."
        } else {
            "See the command output above."
        }
    }

    pub(crate) fn checkpoint(self) -> CoreResult<()> {
        if let Some((store, id)) = self.0
            && store.job_cancellation_requested(id)?
        {
            return Err(CoreError::Cancelled);
        }
        Ok(())
    }

    pub(crate) fn stage(self, stage: &str) -> CoreResult<()> {
        self.checkpoint()?;
        if let Some((store, id)) = self.0 {
            store.update_running_job_stage(id, stage)?;
        }
        Ok(())
    }

    /// Report the steps that are done within the current stage.
    pub(crate) fn progress(self, done: u32, total: u32) -> CoreResult<()> {
        self.checkpoint()?;
        if let Some((store, id)) = self.0 {
            store.update_running_job_progress(id, done, total)?;
        }
        Ok(())
    }

    pub(crate) fn note(self, message: &str) -> CoreResult<()> {
        eprintln!("{message}");
        if let Some((store, id)) = self.0 {
            store.note_job_step(id, message)?;
        }
        Ok(())
    }

    fn trace_command(self, command: &Command) -> CoreResult<Option<CommandTrace<'a>>> {
        self.0
            .map(|(store, job_id)| {
                let argv = std::iter::once(command.get_program())
                    .chain(command.get_args())
                    .map(|arg| redact(&arg.to_string_lossy()))
                    .collect::<Vec<_>>();
                let cwd = command
                    .get_current_dir()
                    .map(|dir| redact(&dir.to_string_lossy()));
                let id = store.begin_job_command(job_id, &argv, cwd.as_deref())?;
                Ok(CommandTrace { store, id })
            })
            .transpose()
    }

    pub(crate) fn status(self, command: &mut Command) -> CoreResult<ExitStatus> {
        self.show(command).map(|output| output.status)
    }

    /// Run a command whose output goes to the job log, or else to the terminal.
    fn show(self, command: &mut Command) -> CoreResult<CommandOutput> {
        if self.is_tracked() || self.1.is_some() {
            command.stdin(Stdio::null());
            finished(self.run(command, self.is_tracked(), None, &mut |_| Ok(()))?)
        } else {
            Ok(CommandOutput {
                status: command.status()?,
                stdout: Vec::new(),
            })
        }
    }

    pub(crate) fn visible(self, command: Command, failure_prefix: &str) -> CoreResult<()> {
        self.visible_output(command, failure_prefix).map(drop)
    }

    /// Like [`Self::visible`], and returns the end of standard output if it was
    /// captured for the job log.
    pub(crate) fn visible_output(
        self,
        mut command: Command,
        failure_prefix: &str,
    ) -> CoreResult<Vec<u8>> {
        let CommandOutput { status, stdout } =
            self.show(&mut command).map_err(|error| match error {
                CoreError::Cancelled => error,
                _ => CoreError::OperationUnavailable(format!("{failure_prefix}: {error}")),
            })?;
        if !status.success() {
            return Err(CoreError::OperationUnavailable(format!(
                "{failure_prefix} ({status}). {}",
                self.output_hint()
            )));
        }
        Ok(stdout)
    }

    pub(crate) fn capture(self, command: &mut Command, failure_prefix: &str) -> CoreResult<String> {
        let output = if self.is_tracked() || self.1.is_some() {
            command.stdin(Stdio::null());
            let CommandOutput { status, stdout, .. } =
                finished(self.run(command, true, None, &mut |_| Ok(()))?)?;
            if !status.success() {
                return Err(CoreError::OperationUnavailable(format!(
                    "{failure_prefix} ({status}).{}",
                    if self.is_tracked() {
                        " See the job's command logs."
                    } else {
                        ""
                    }
                )));
            }
            stdout
        } else {
            let output = command.output().map_err(|error| {
                CoreError::OperationUnavailable(format!("{failure_prefix}: {error}"))
            })?;
            if !output.status.success() {
                return Err(CoreError::OperationUnavailable(format!(
                    "{failure_prefix}: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                )));
            }
            output.stdout
        };
        Ok(String::from_utf8_lossy(&output).trim().to_owned())
    }

    /// Run a short check of a tool. A check that ran out of time says nothing
    /// about the tool, so it is reported apart from one that failed.
    pub(crate) fn probe(self, command: &mut Command) -> Probe {
        command.stdin(Stdio::null());
        match self.run(command, true, None, &mut |_| Ok(())) {
            Ok(Some(output)) if output.status.success() => {
                Probe::Passed(String::from_utf8_lossy(&output.stdout).trim().to_owned())
            }
            Ok(None) => Probe::TimedOut,
            _ => Probe::Failed,
        }
    }

    /// Run a command as the leader of its own process group until it ends, the
    /// job is cancelled, or the time limit passes (`None`). With `capture`, its
    /// output goes to `observe`, the job log and the result; without it, the
    /// command keeps the output streams it was given. `input` is written to
    /// standard input before any output is read, so it must fit in a pipe.
    pub(crate) fn run(
        self,
        command: &mut Command,
        capture: bool,
        input: Option<&[u8]>,
        observe: OutputObserver<'_>,
    ) -> CoreResult<Option<CommandOutput>> {
        self.checkpoint()?;
        lead_group(command);
        if input.is_some() {
            command.stdin(Stdio::piped());
        }
        if capture {
            command.stdout(Stdio::piped()).stderr(Stdio::piped());
        }
        let trace = self.trace_command(command)?;
        let result = (|| {
            let mut child = command.spawn()?;
            if let Some(input) = input {
                let written = child.stdin.take().expect("piped stdin").write_all(input);
                if let Err(error) = written {
                    stop_child(&mut child)?;
                    return Err(error.into());
                }
            }
            self.supervise(&mut child, trace, observe)
        })();
        if let Some(trace) = trace {
            trace.finish(match &result {
                Ok(Some(output)) => output.status.to_string(),
                Ok(None) => timed_out().to_string(),
                Err(CoreError::Cancelled) => "Cancelled".into(),
                Err(error) => redact(&error.to_string()),
            });
        }
        result
    }

    pub(crate) fn wait_for_child(self, child: &mut Child) -> CoreResult<ExitStatus> {
        finished(self.supervise(child, None, &mut |_| Ok(()))?).map(|output| output.status)
    }

    fn supervise(
        self,
        child: &mut Child,
        trace: Option<CommandTrace<'_>>,
        observe: OutputObserver<'_>,
    ) -> CoreResult<Option<CommandOutput>> {
        let mut pipes = Pipes::open(child, trace);
        let result = self.wait_for_exit(child, &mut pipes, observe);
        if !matches!(result, Ok(Some(_))) {
            stop_child(child)?;
            pipes.receive_rest(KILLED_GRACE);
        }
        let stdout = pipes.finish();
        Ok(result?.map(|status| CommandOutput { status, stdout }))
    }

    /// The only wait loop: it follows the output, and between chunks checks for
    /// cancellation, the time limit, and the end of the process.
    fn wait_for_exit(
        self,
        child: &mut Child,
        pipes: &mut Pipes<'_>,
        observe: OutputObserver<'_>,
    ) -> CoreResult<Option<ExitStatus>> {
        let started = Instant::now();
        // Most commands finish in milliseconds, or soon after closing their
        // output, so poll quickly at first and then back off.
        let mut waiting_since = started;
        loop {
            self.checkpoint()?;
            if has_exited(child)? {
                pipes.receive(Instant::now() + LEFTOVER_GRACE, observe)?;
                if pipes.open > 0 {
                    // Something the command started is still holding its output
                    // open. It is no longer part of the work, and waiting for
                    // it would also postpone cancellation and the time limit.
                    kill_group(child);
                    pipes.receive_rest(KILLED_GRACE);
                }
                return Ok(Some(child.wait()?));
            }
            if self.1.is_some_and(|timeout| started.elapsed() >= timeout) {
                return Ok(None);
            }
            let pause = (waiting_since.elapsed() / 10).clamp(SHORTEST_POLL, LONGEST_POLL);
            if pipes.open == 0 {
                thread::sleep(pause);
            } else {
                pipes.receive(Instant::now() + pause, observe)?;
                if pipes.open == 0 {
                    waiting_since = Instant::now();
                }
            }
        }
    }

    /// Reserve the non-cancellable commit phase. The store writes success and
    /// the final asset ID in the same transaction that inserts the asset.
    pub(crate) fn begin_asset_commit(
        self,
        result: serde_json::Value,
    ) -> CoreResult<Option<AssetJob<'a>>> {
        self.begin_commit()?;
        Ok(self.0.map(|(_, id)| AssetJob { id, result }))
    }

    pub(crate) fn begin_commit(self) -> CoreResult<()> {
        if let Some((store, id)) = self.0
            && let Err(error) = store.update_job(id, JobState::Validating, 90, None, None)
        {
            self.checkpoint()?;
            return Err(error);
        }
        Ok(())
    }
}

/// Whether the child has ended, without reaping it. Until it is reaped, its
/// process group ID cannot be reused, so the group can still be killed safely.
fn has_exited(child: &mut Child) -> io::Result<bool> {
    #[cfg(unix)]
    if let Some(pid) = rustix::process::Pid::from_raw(child.id() as i32) {
        use rustix::process::{WaitId, WaitIdOptions, waitid};
        let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
        return match waitid(WaitId::Pid(pid), options) {
            Err(rustix::io::Errno::INTR) => Ok(false),
            status => Ok(status?.is_some()),
        };
    }
    Ok(child.try_wait()?.is_some())
}

/// Start the command as the leader of its own process group.
pub(crate) fn lead_group(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(not(unix))]
    let _ = command;
}

/// Kill the process group the child leads. Returns `false` if it leads none.
fn kill_group(child: &Child) -> bool {
    #[cfg(unix)]
    {
        use rustix::process::{Pid, Signal, kill_process_group};
        Pid::from_raw(child.id() as i32)
            .is_some_and(|group| kill_process_group(group, Signal::KILL).is_ok())
    }
    #[cfg(not(unix))]
    {
        let _ = child;
        false
    }
}

/// End the child and whatever else is in the process group it leads.
pub(crate) fn stop_child(child: &mut Child) -> CoreResult<()> {
    if !kill_group(child) {
        let _ = child.kill();
    }
    child.wait()?;
    Ok(())
}

fn timed_out() -> CoreError {
    CoreError::OperationUnavailable("Worker timed out.".into())
}

/// Treat running out of time as an ordinary failure.
pub(crate) fn finished(output: Option<CommandOutput>) -> CoreResult<CommandOutput> {
    output.ok_or_else(timed_out)
}

/// A command's captured output. Each pipe is read on its own thread; everything
/// that touches the job happens on the thread that waits for the command.
struct Pipes<'a> {
    chunks: mpsc::Receiver<(Stream, io::Result<Vec<u8>>)>,
    /// Pipes that have not reached their end yet.
    open: usize,
    stdout: LogTail<'a>,
    stderr: LogTail<'a>,
}

#[derive(Clone, Copy, PartialEq)]
enum Stream {
    Stdout,
    Stderr,
}

impl<'a> Pipes<'a> {
    fn open(child: &mut Child, trace: Option<CommandTrace<'a>>) -> Self {
        let (sender, chunks) = mpsc::sync_channel(PIPE_BACKLOG);
        let mut open = 0;
        if let Some(pipe) = child.stdout.take() {
            open += 1;
            read_pipe(pipe, Stream::Stdout, sender.clone());
        }
        if let Some(pipe) = child.stderr.take() {
            open += 1;
            read_pipe(pipe, Stream::Stderr, sender);
        }
        Self {
            chunks,
            open,
            stdout: LogTail::new(trace, false),
            stderr: LogTail::new(trace, true),
        }
    }

    /// Handle output until every pipe has ended or `until` has passed.
    fn receive(&mut self, until: Instant, observe: OutputObserver<'_>) -> CoreResult<()> {
        while self.open > 0 {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            let Ok((stream, chunk)) = self.chunks.recv_timeout(left) else {
                break;
            };
            let chunk = chunk.inspect_err(|_| self.open -= 1)?;
            if chunk.is_empty() {
                self.open -= 1;
            } else if stream == Stream::Stdout {
                self.stdout.push(&chunk);
                observe(&chunk)?;
            } else {
                self.stderr.push(&chunk);
            }
        }
        Ok(())
    }

    /// Collect what a killed process group had already written. A process that
    /// left the group can keep a pipe open for as long as it likes, so its
    /// reader thread is abandoned; it ends with that process.
    fn receive_rest(&mut self, limit: Duration) {
        let _ = self.receive(Instant::now() + limit, &mut |_| Ok(()));
    }

    fn finish(self) -> Vec<u8> {
        self.stderr.finish();
        self.stdout.finish()
    }
}

/// Send a pipe's contents as they arrive, then an empty chunk at its end.
fn read_pipe(
    mut pipe: impl Read + Send + 'static,
    stream: Stream,
    chunks: mpsc::SyncSender<(Stream, io::Result<Vec<u8>>)>,
) {
    thread::spawn(move || {
        let mut buffer = [0; 4096];
        loop {
            let chunk = match pipe.read(&mut buffer) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => result.map(|count| buffer[..count].to_vec()),
            };
            let ended = chunk.as_ref().map_or(true, Vec::is_empty);
            if chunks.send((stream, chunk)).is_err() || ended {
                return;
            }
        }
    });
}

/// The end of one output stream, saved to the job log as it grows.
struct LogTail<'a> {
    trace: Option<CommandTrace<'a>>,
    stderr: bool,
    bytes: Vec<u8>,
    truncated: bool,
    last_saved: Option<Instant>,
}

impl<'a> LogTail<'a> {
    fn new(trace: Option<CommandTrace<'a>>, stderr: bool) -> Self {
        Self {
            trace,
            stderr,
            bytes: Vec::new(),
            truncated: false,
            last_saved: None,
        }
    }

    fn push(&mut self, chunk: &[u8]) {
        self.bytes.extend_from_slice(chunk);
        if self.bytes.len() > LOG_TAIL_BYTES {
            self.bytes.drain(..self.bytes.len() - LOG_TAIL_BYTES);
            self.truncated = true;
        }
        if self
            .last_saved
            .is_none_or(|last| last.elapsed() >= LOG_SAVE_INTERVAL)
        {
            self.save(false);
            self.last_saved = Some(Instant::now());
        }
    }

    fn save(&self, complete: bool) {
        if let Some(trace) = self.trace {
            trace.save(self.stderr, &self.bytes, self.truncated, complete);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.save(true);
        self.bytes
    }
}

impl CommandTrace<'_> {
    fn save(self, stderr: bool, tail: &[u8], truncated: bool, complete: bool) {
        let mut tail = tail;
        if truncated {
            tail = tail
                .iter()
                .position(|byte| *byte == b'\n' || *byte == b'\r')
                .map_or(&[], |end| &tail[end + 1..]);
        }
        if !complete {
            tail = tail
                .iter()
                .rposition(|byte| *byte == b'\n' || *byte == b'\r')
                .map_or(&[], |end| &tail[..=end]);
        }
        if let Err(error) = self.store.update_job_command_log(
            self.id,
            stderr,
            &redact(&String::from_utf8_lossy(tail)),
            truncated,
        ) {
            eprintln!("Could not save job command log: {error}");
        }
    }

    fn finish(self, outcome: String) {
        if let Err(error) = self.store.end_job_command(self.id, &outcome) {
            eprintln!("Could not finalize job command: {error}");
        }
    }
}

pub(crate) fn redact(text: &str) -> String {
    let mut sanitized = String::new();
    for line in text.split_inclusive(['\n', '\r']) {
        let lower = line.to_ascii_lowercase();
        if [
            "authorization:",
            "authorization=",
            "bearer ",
            "access_token=",
            "hf_token=",
            "password=",
            "token:",
        ]
        .iter()
        .any(|marker| lower.contains(marker))
        {
            sanitized.push_str("[redacted]");
            if let Some(end) = line.chars().last().filter(|end| matches!(end, '\n' | '\r')) {
                sanitized.push(end);
            }
            continue;
        }
        for word in line.split_inclusive(char::is_whitespace) {
            let value = word.trim_end();
            let suffix = &word[value.len()..];
            if value
                .split(|character: char| !character.is_ascii_alphanumeric() && character != '_')
                .any(|part| {
                    part.strip_prefix("hf_")
                        .is_some_and(|token| token.len() >= 16)
                })
            {
                sanitized.push_str("[redacted]");
            } else if let Some((prefix, url)) = value.split_once("://") {
                sanitized.push_str(prefix);
                sanitized.push_str("://");
                let path = url.split(['?', '#']).next().unwrap_or_default();
                let authority = path.split('/').next().unwrap_or_default();
                sanitized.push_str(
                    path.strip_prefix(
                        authority
                            .split_once('@')
                            .map_or("", |(user, _)| &authority[..=user.len()]),
                    )
                    .unwrap_or(path),
                );
                if path.len() != url.len() {
                    sanitized.push_str("?[redacted]");
                }
            } else {
                sanitized.push_str(value);
            }
            sanitized.push_str(suffix);
        }
    }
    sanitized
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn bounds_untracked_probe_time_and_captures_successful_output() {
        let probe = JobExecution::default().with_timeout(Duration::from_millis(500));
        assert_eq!(
            probe
                .capture(Command::new("sh").args(["-c", "echo GPU"]), "probe")
                .unwrap(),
            "GPU"
        );
        let start = Instant::now();
        let error = probe
            .capture(Command::new("sh").args(["-c", "sleep 15"]), "probe")
            .unwrap_err();
        assert!(error.to_string().contains("timed out"));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn stopping_a_tracked_runtime_command_reaps_its_process_group_and_closes_the_log() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-runtime-stop-{}", uuid::Uuid::new_v4()));
        let store = Store::open(&root).unwrap();
        let job = store
            .create_running_job(
                "runtime.pixal3d.install_models",
                None,
                &serde_json::json!({}),
            )
            .unwrap();
        let cache = root.join("partial-download");
        thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let mut command = Command::new("/bin/sh");
                command
                    .args(["-c", "printf partial > \"$1\"; sleep 30", "fixture"])
                    .arg(&cache);
                JobExecution::for_job(&store, &job.id).status(&mut command)
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !cache.exists() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            store.cancel_job(&job.id).unwrap();
            assert!(matches!(worker.join().unwrap(), Err(CoreError::Cancelled)));
        });
        assert_eq!(std::fs::read(&cache).unwrap(), b"partial");
        let steps = store.job_steps(&job.id).unwrap();
        let command = steps.iter().flat_map(|step| &step.commands).next().unwrap();
        assert_eq!(command.outcome.as_deref(), Some("Cancelled"));
        assert!(command.ended_at.is_some());
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    fn tracked_job(name: &str) -> (std::path::PathBuf, Store, crate::Job) {
        let root = std::env::temp_dir().join(format!("{name}-{}", uuid::Uuid::new_v4()));
        let store = Store::open(&root).unwrap();
        let job = store
            .create_running_job("runtime.models.install", None, &serde_json::json!({}))
            .unwrap();
        (root, store, job)
    }

    fn is_running(pid: &str) -> bool {
        Command::new("/bin/kill")
            .args(["-0", pid])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    }

    #[test]
    fn a_finished_command_does_not_wait_for_processes_it_left_behind() {
        let (root, store, job) = tracked_job("meshharbor-leftover");
        let started = Instant::now();
        let pid = JobExecution::for_job(&store, &job.id)
            .capture(
                Command::new("/bin/sh").args(["-c", "sleep 30 & echo $!"]),
                "fixture",
            )
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(10));
        let deadline = Instant::now() + Duration::from_secs(5);
        while is_running(&pid) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!is_running(&pid), "the leftover process was not stopped");
        let steps = store.job_steps(&job.id).unwrap();
        let command = steps.iter().flat_map(|step| &step.commands).next().unwrap();
        assert_eq!(command.stdout.trim(), pid);
        assert_eq!(command.outcome.as_deref(), Some("exit status: 0"));
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cancel_and_timeout_do_not_wait_for_a_process_that_left_the_group() {
        // The child moves to its own session, so killing the group misses it
        // and it keeps both pipes open.
        const ESCAPE: &str = "perl -MPOSIX -e 'POSIX::setsid(); sleep 30' & sleep 30";
        let (root, store, job) = tracked_job("meshharbor-escaped");
        let started = Instant::now();
        let error = JobExecution::default()
            .with_timeout(Duration::from_secs(1))
            .capture(Command::new("/bin/sh").args(["-c", ESCAPE]), "fixture")
            .unwrap_err();
        assert!(error.to_string().contains("timed out"));
        thread::scope(|scope| {
            let worker = scope.spawn(|| {
                JobExecution::for_job(&store, &job.id)
                    .status(Command::new("/bin/sh").args(["-c", ESCAPE]))
            });
            thread::sleep(Duration::from_secs(1));
            store.cancel_job(&job.id).unwrap();
            assert!(matches!(worker.join().unwrap(), Err(CoreError::Cancelled)));
        });
        assert!(started.elapsed() < Duration::from_secs(15));
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
