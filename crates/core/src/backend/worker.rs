//! Runs a worker and follows what it reports about its progress.
//!
//! A worker prints `=== <stage> ===` when a stage starts, and
//! `=== progress <done>/<total> ===` after each step within one. Anything else
//! it prints only goes to the job's log.

use std::{
    process::{Command, Stdio},
    time::Duration,
};

use crate::{
    CoreError, CoreResult,
    job_execution::{CommandOutput, JobExecution, finished},
};

/// Longer lines are not reports.
const MAX_REPORT_BYTES: usize = 512;

#[derive(Debug, PartialEq, Eq)]
enum Report<'a> {
    Stage(&'a str),
    Progress { done: u32, total: u32 },
}

fn parse_report(line: &str) -> Option<Report<'_>> {
    let report = line.trim().strip_prefix("=== ")?.strip_suffix(" ===")?;
    if let Some(steps) = report.strip_prefix("progress ") {
        let (done, total) = steps.split_once('/')?;
        let (done, total) = (done.parse().ok()?, total.parse().ok()?);
        return (done <= total && total > 0).then_some(Report::Progress { done, total });
    }
    (!report.is_empty()
        && report.len() <= 40
        && report
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'))
    .then_some(Report::Stage(report))
}

/// The time limit for a generation, which can be changed for slow computers.
pub(crate) fn generation_time_limit() -> CoreResult<Duration> {
    let seconds = match std::env::var("MESHHARBOR_GENERATION_TIMEOUT_SECS") {
        Ok(value) => value
            .parse()
            .ok()
            .filter(|seconds| *seconds > 0)
            .ok_or_else(|| {
                CoreError::InvalidInput(
                    "MESHHARBOR_GENERATION_TIMEOUT_SECS must be a positive integer.".into(),
                )
            })?,
        Err(_) => 2 * 60 * 60,
    };
    Ok(Duration::from_secs(seconds))
}

/// Run a worker to its end. `input` goes to its standard input and nowhere else.
pub(crate) fn run_worker(
    command: &mut Command,
    execution: JobExecution<'_>,
    input: Option<&[u8]>,
) -> CoreResult<CommandOutput> {
    let tracked = execution.is_tracked();
    if !tracked {
        command.stdout(Stdio::null()).stderr(Stdio::inherit());
    } else if input.is_none() {
        command.stdin(Stdio::null());
    }
    let mut line = Vec::new();
    let mut oversized = false;
    let output = execution.run(command, tracked, input, &mut |bytes| {
        for chunk in bytes.split_inclusive(|byte| *byte == b'\n') {
            if !oversized && line.len() + chunk.len() <= MAX_REPORT_BYTES {
                line.extend_from_slice(chunk);
            } else {
                oversized = true;
            }
            if chunk.ends_with(b"\n") {
                let report = std::str::from_utf8(&line)
                    .ok()
                    .filter(|_| !oversized)
                    .and_then(parse_report);
                match report {
                    Some(Report::Stage(stage)) => execution.stage(stage)?,
                    Some(Report::Progress { done, total }) => execution.progress(done, total)?,
                    None => {}
                }
                line.clear();
                oversized = false;
            }
        }
        Ok(())
    })?;
    finished(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_report_lines_are_reports() {
        assert_eq!(
            parse_report("=== texture_flow ==="),
            Some(Report::Stage("texture_flow"))
        );
        assert_eq!(
            parse_report("=== progress 3/12 ==="),
            Some(Report::Progress { done: 3, total: 12 })
        );
        for line in [
            "=== model log ===",
            "printed === pbr_export ===",
            "=== progress 13/12 ===",
            "=== progress 0/0 ===",
            "=== progress x/2 ===",
            "===  ===",
            "=== /private/path ===",
        ] {
            assert_eq!(parse_report(line), None, "{line}");
        }
    }
}

#[cfg(all(test, unix))]
mod process_tests {
    use super::*;
    use crate::{MODEL_GENERATION_OPERATION, Store};
    use serde_json::json;
    use uuid::Uuid;

    #[test]
    fn a_deadline_stops_the_worker_and_finishes_the_trace() {
        let root = std::env::temp_dir().join(format!("generation-timeout-{}", Uuid::new_v4()));
        let store = Store::open(&root).unwrap();
        let job = store
            .create_running_job(MODEL_GENERATION_OPERATION, None, &json!({}))
            .unwrap();
        let execution =
            JobExecution::for_job(&store, &job.id).with_timeout(Duration::from_millis(100));
        let Err(error) = run_worker(
            Command::new("sh").args(["-c", "sleep 30 & wait"]),
            execution,
            None,
        ) else {
            panic!("the worker was not stopped");
        };
        assert!(error.to_string().contains("timed out"));
        let steps = store.job_steps(&job.id).unwrap();
        let command = steps.iter().flat_map(|step| &step.commands).next().unwrap();
        assert!(command.ended_at.is_some());
        assert!(command.outcome.as_deref().unwrap().contains("timed out"));
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn text_input_goes_to_the_worker_and_the_pipe_is_closed() {
        let mut command = Command::new("sh");
        command.args(["-c", "test \"$(cat)\" = '도자기 컵'"]);
        let output = run_worker(
            &mut command,
            JobExecution::default(),
            Some("도자기 컵".as_bytes()),
        )
        .unwrap();
        assert!(output.status.success());
    }

    #[test]
    fn a_tracked_worker_saves_its_stages_and_a_bounded_redacted_log() {
        let root =
            std::env::temp_dir().join(format!("meshharbor-generation-trace-{}", Uuid::new_v4()));
        let store = Store::open(&root).unwrap();
        let job = store
            .create_running_job("model.generate", None, &json!({}))
            .unwrap();
        let execution = JobExecution::for_job(&store, &job.id);
        execution.stage("initialize_model").unwrap();
        let mut command = Command::new("sh");
        command.args(["-c", "cat >/dev/null; printf '%32768s\\n' ''; printf '=== shape_hr ===\\n=== progress 2/12 ===\\n=== mesh_export ===\\n'; printf '%s\\n' \"$WORKER_MESSAGE\" >&2; exit 17"])
            .env("WORKER_MESSAGE", "Invalid URL https://user:secret@example.invalid/file?sig=temporary");
        let output = run_worker(&mut command, execution, Some(b"private prompt")).unwrap();
        assert_eq!(output.status.code(), Some(17));
        let steps = store.job_steps(&job.id).unwrap();
        assert_eq!(steps.len(), 4);
        assert_eq!(steps[2].stage.as_deref(), Some("shape_hr"));
        assert_eq!(steps[3].stage.as_deref(), Some("mesh_export"));
        let worker = &steps[1].commands[0];
        assert!(worker.truncated);
        assert!(worker.stdout.len() <= 16 * 1024);
        assert!(
            worker
                .stderr
                .contains("https://example.invalid/file?[redacted]")
        );
        let serialized = serde_json::to_string(&steps).unwrap();
        assert!(!serialized.contains("temporary"));
        assert!(!serialized.contains("secret"));
        assert!(!serialized.contains("private prompt"));
        assert!(worker.outcome.as_deref().unwrap().contains("17"));
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
