//! Job records, their steps and command logs, and state changes.
use std::time::Duration;

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    Queued,
    Running,
    Validating,
    Succeeded,
    Failed,
    Cancelling,
    Cancelled,
}

impl JobState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Validating => "validating",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Cancelling => "cancelling",
            Self::Cancelled => "cancelled",
        }
    }

    fn parse(value: &str) -> CoreResult<Self> {
        match value {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "validating" => Ok(Self::Validating),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "cancelling" => Ok(Self::Cancelling),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(CoreError::InvalidInput(format!(
                "Unknown job state '{value}'."
            ))),
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Job {
    pub id: String,
    pub operation: String,
    pub state: JobState,
    pub input_asset_id: Option<String>,
    #[serde(default)]
    pub input_asset_name: Option<String>,
    pub parameters: Value,
    pub progress: u8,
    pub result: Option<Value>,
    pub error: Option<Value>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub started_at: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
    /// How far the current stage is, if it reports that.
    #[serde(default)]
    pub stage_progress: Option<StageProgress>,
    /// How long a running job still needs, judged by the last similar job.
    #[serde(default)]
    pub remaining_ms: Option<u64>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize, schemars::JsonSchema)]
pub struct StageProgress {
    pub done: u32,
    pub total: u32,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct JobStep {
    pub id: i64,
    pub state: JobState,
    pub stage: Option<String>,
    pub at: String,
    pub message: Option<String>,
    pub commands: Vec<JobCommand>,
}

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct JobCommand {
    pub id: i64,
    pub argv: Vec<String>,
    pub cwd: Option<String>,
    pub started_at: String,
    pub ended_at: Option<String>,
    pub outcome: Option<String>,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
}

/// Finished jobs older than an age limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct JobHistoryPrune {
    /// Jobs that can be deleted, or that were.
    pub jobs: u64,
    /// Old cloud jobs whose files may still be retrievable.
    pub kept_cloud_jobs: u64,
}

impl Store {
    /// List persisted job records, newest update first. This does not resume or modify jobs.
    pub fn list_jobs(&self, limit: usize) -> CoreResult<Vec<Job>> {
        self.query_jobs(
            "ORDER BY j.updated_at DESC, j.id DESC LIMIT ?1",
            [limit.clamp(1, 200) as i64],
        )
    }

    pub fn list_dashboard_jobs(&self, limit: usize, before: Option<&str>) -> CoreResult<Vec<Job>> {
        let limit = limit.clamp(1, 200) as i64;
        if let Some(before) = before {
            return self.query_jobs(
                "WHERE j.state IN ('succeeded','failed','cancelled')
                 AND (j.updated_at, j.id) < (SELECT updated_at, id FROM jobs WHERE id=?2
                    AND state IN ('succeeded','failed','cancelled'))
                 ORDER BY j.updated_at DESC, j.id DESC LIMIT ?1",
                params![limit, before],
            );
        }
        // Bound the terminal page independently of the active queue. Both sets
        // and their input names come from the same SQLite statement/snapshot.
        self.query_jobs(
            "WHERE j.id IN (
                SELECT id FROM jobs WHERE state NOT IN ('succeeded','failed','cancelled')
                UNION ALL SELECT id FROM (
                    SELECT id FROM jobs WHERE state IN ('succeeded','failed','cancelled')
                    ORDER BY updated_at DESC, id DESC LIMIT ?1
                )
             )
             ORDER BY j.state IN ('succeeded','failed','cancelled'), j.updated_at DESC, j.id DESC",
            [limit],
        )
    }

    pub fn list_runtime_jobs(&self, backend: &str) -> CoreResult<Vec<Job>> {
        self.query_jobs(
            "WHERE j.operation GLOB 'runtime.*' AND json_extract(j.parameters_json, '$.backend_id') = ?1
             ORDER BY j.updated_at DESC, j.id DESC LIMIT 6",
            [backend],
        )
    }

    pub fn get_job(&self, id: &str) -> CoreResult<Option<Job>> {
        Ok(self.query_jobs("WHERE j.id=?1", [id])?.pop())
    }

    fn query_jobs(
        &self,
        clause: &'static str,
        params: impl rusqlite::Params,
    ) -> CoreResult<Vec<Job>> {
        let conn = self.writer();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT j.id,j.operation,j.state,j.input_asset_id,j.parameters_json,j.progress,
                    j.result_json,j.error_json,j.created_at,j.updated_at,j.started_at,j.stage,a.name,
                    j.stage_done,j.stage_total
             FROM jobs AS j LEFT JOIN assets AS a ON a.id=j.input_asset_id {clause}"
        ))?;
        let mut rows = statement.query(params)?;
        let mut jobs = Vec::new();
        while let Some(row) = rows.next()? {
            let json = |index: usize| -> CoreResult<Option<Value>> {
                Ok(row
                    .get::<_, Option<String>>(index)?
                    .map(|value| serde_json::from_str(&value))
                    .transpose()?)
            };
            jobs.push(Job {
                id: row.get(0)?,
                operation: row.get(1)?,
                state: JobState::parse(&row.get::<_, String>(2)?)?,
                input_asset_id: row.get(3)?,
                parameters: serde_json::from_str(&row.get::<_, String>(4)?)?,
                progress: row.get(5)?,
                result: json(6)?,
                error: json(7)?,
                created_at: row.get(8)?,
                updated_at: row.get(9)?,
                started_at: row.get(10)?,
                stage: row.get(11)?,
                input_asset_name: row.get(12)?,
                stage_progress: match (row.get(13)?, row.get(14)?) {
                    (Some(done), Some(total)) => Some(StageProgress { done, total }),
                    _ => None,
                },
                remaining_ms: None,
            });
        }
        for job in &mut jobs {
            estimate::add(&conn, job)?;
        }
        Ok(jobs)
    }

    pub fn create_job(
        &self,
        operation: &str,
        input_asset_id: Option<&str>,
        parameters: &Value,
    ) -> CoreResult<Job> {
        self.create_owned_job(operation, input_asset_id, parameters, false, None)
    }

    pub fn create_running_job(
        &self,
        operation: &str,
        input_asset_id: Option<&str>,
        parameters: &Value,
    ) -> CoreResult<Job> {
        self.create_owned_job(operation, input_asset_id, parameters, true, None)
    }

    pub fn create_owned_job(
        &self,
        operation: &str,
        input_asset_id: Option<&str>,
        parameters: &Value,
        running: bool,
        owner: Option<&str>,
    ) -> CoreResult<Job> {
        let id = format!("job_{}", Uuid::new_v4().simple());
        let now = timestamp()?;
        let parameters_json = serde_json::to_string(parameters)?;
        let state = if running {
            JobState::Running
        } else {
            JobState::Queued
        };
        let conn = self.writer();
        conn.execute(
            "INSERT INTO jobs (id,operation,state,input_asset_id,parameters_json,progress,created_at,updated_at,started_at,service_owner)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?7,?8,?9)",
            params![id, operation, state.as_str(), input_asset_id, parameters_json,
                if running { 5 } else { 0 }, now, running.then_some(&now), owner],
        )?;
        drop(conn);
        self.get_job(&id)?
            .ok_or_else(|| CoreError::Conflict("Created job was not visible after commit.".into()))
    }

    pub fn update_job(
        &self,
        id: &str,
        next_state: JobState,
        progress: u8,
        result: Option<Value>,
        error: Option<Value>,
    ) -> CoreResult<Job> {
        if progress > 100 {
            return Err(CoreError::InvalidInput(
                "Job progress must be in the range 0 to 100.".into(),
            ));
        }
        let now = timestamp()?;
        let result_json = result.as_ref().map(serde_json::to_string).transpose()?;
        let error_json = error.as_ref().map(serde_json::to_string).transpose()?;
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = job_state_from_transaction(&transaction, id)?;
        if !valid_transition(&current, &next_state) {
            return Err(CoreError::Conflict(format!(
                "Job state cannot transition from '{}' to '{}'.",
                current.as_str(),
                next_state.as_str()
            )));
        }
        transaction.execute(
            "UPDATE jobs SET state=?2,progress=?3,result_json=COALESCE(?4,result_json),error_json=COALESCE(?5,error_json),updated_at=?6,
             started_at=CASE WHEN ?2='running' AND started_at IS NULL THEN ?6 ELSE started_at END WHERE id=?1",
            params![id, next_state.as_str(), progress, result_json, error_json, now],
        )?;
        transaction.commit()?;
        drop(conn);
        self.get_job(id)?
            .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))
    }

    pub fn update_running_job_stage(&self, id: &str, stage: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET stage=?2,stage_done=NULL,stage_total=NULL,updated_at=?3
             WHERE id=?1 AND state='running' AND stage IS NOT ?2",
            params![id, stage, timestamp()?],
        )?;
        Ok(())
    }

    pub fn update_running_job_progress(&self, id: &str, done: u32, total: u32) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET stage_done=?2,stage_total=?3,updated_at=?4 WHERE id=?1 AND state='running'",
            params![id, done, total, timestamp()?],
        )?;
        Ok(())
    }

    /// Save the provider's task identifier even if cancellation followed the paid submission.
    pub fn record_cloud_generation_task(&self, id: &str, task_id: &str) -> CoreResult<()> {
        self.record_cloud_task(id, task_id, "$.cloud_task_id")
    }

    pub fn record_cloud_conversion_task(&self, id: &str, task_id: &str) -> CoreResult<()> {
        self.record_cloud_task(id, task_id, "$.cloud_conversion_task_id")
    }

    fn record_cloud_task(&self, id: &str, task_id: &str, field: &str) -> CoreResult<()> {
        let conn = self.writer();
        let updated = conn.execute(
            "UPDATE jobs SET parameters_json=json_set(parameters_json, ?4, ?2),updated_at=?3
             WHERE id=?1 AND operation='model.generate' AND state IN ('running','cancelling')
                 AND json_extract(parameters_json, ?4) IS NULL",
            params![id, task_id, timestamp()?, field],
        )?;
        if updated != 1 {
            return Err(CoreError::Conflict(
                "Cannot record a second or inactive cloud task.".into(),
            ));
        }
        Ok(())
    }

    pub fn finish_job(&self, id: &str, result: CoreResult<Value>) -> CoreResult<()> {
        let now = timestamp()?;
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current = job_state_from_transaction(&transaction, id)?;
        if current.is_terminal() {
            return Ok(());
        }
        let (next, value, error) = match result {
            _ if current == JobState::Cancelling => (JobState::Cancelled, None, None),
            Err(CoreError::Cancelled) => (JobState::Cancelled, None, None),
            Err(error) => (
                JobState::Failed,
                None,
                Some(serde_json::json!({"message":error.to_string()})),
            ),
            Ok(value) => {
                if current != JobState::Validating {
                    transaction.execute(
                        "UPDATE jobs SET state='validating',progress=90,updated_at=?2 WHERE id=?1",
                        params![id, now],
                    )?;
                }
                (JobState::Succeeded, Some(value), None)
            }
        };
        transaction.execute(
            "UPDATE jobs SET state=?2,progress=100,result_json=?3,error_json=?4,updated_at=?5 WHERE id=?1",
            params![id, next.as_str(), value.map(|value| value.to_string()), error.map(|error| error.to_string()), now],
        )?;
        transaction.commit()?;
        Ok(())
    }

    pub(crate) fn note_job_step(&self, job_id: &str, message: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE job_steps SET message=?2 WHERE id=(SELECT id FROM job_steps WHERE job_id=?1 ORDER BY id DESC LIMIT 1)",
            params![job_id, message],
        )?;
        Ok(())
    }

    pub(crate) fn begin_job_command(
        &self,
        job_id: &str,
        argv: &[String],
        cwd: Option<&str>,
    ) -> CoreResult<i64> {
        let conn = self.writer();
        conn.execute(
            "INSERT INTO job_commands(step_id,argv_json,cwd,started_at)
             VALUES ((SELECT id FROM job_steps WHERE job_id=?1 ORDER BY id DESC LIMIT 1),?2,?3,?4)",
            params![job_id, serde_json::to_string(argv)?, cwd, timestamp()?],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub(crate) fn update_job_command_log(
        &self,
        id: i64,
        stderr: bool,
        tail: &str,
        truncated: bool,
    ) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            if stderr {
                "UPDATE job_commands SET stderr=?2,truncated=truncated OR ?3 WHERE id=?1"
            } else {
                "UPDATE job_commands SET stdout=?2,truncated=truncated OR ?3 WHERE id=?1"
            },
            params![id, tail, truncated],
        )?;
        Ok(())
    }

    pub(crate) fn end_job_command(&self, id: i64, outcome: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE job_commands SET ended_at=?2,outcome=?3 WHERE id=?1",
            params![id, timestamp()?, outcome],
        )?;
        Ok(())
    }

    pub fn job_steps(&self, job_id: &str) -> CoreResult<Vec<JobStep>> {
        let conn = self.writer();
        if !conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM jobs WHERE id=?1)",
            [job_id],
            |row| row.get::<_, bool>(0),
        )? {
            return Err(CoreError::NotFound(format!(
                "Job '{job_id}' was not found."
            )));
        }
        let mut steps = conn.prepare(
            "SELECT id,state,stage,at,message FROM job_steps WHERE job_id=?1 ORDER BY id",
        )?;
        let mut commands = conn.prepare("SELECT id,argv_json,cwd,started_at,ended_at,outcome,stdout,stderr,truncated FROM job_commands WHERE step_id=?1 ORDER BY id")?;
        let mut rows = steps.query([job_id])?;
        let mut history = Vec::new();
        while let Some(row) = rows.next()? {
            let step_id = row.get::<_, i64>(0)?;
            let mut command_rows = commands.query([step_id])?;
            let mut entries = Vec::new();
            while let Some(command) = command_rows.next()? {
                entries.push(JobCommand {
                    id: command.get(0)?,
                    argv: serde_json::from_str(&command.get::<_, String>(1)?)?,
                    cwd: command.get(2)?,
                    started_at: command.get(3)?,
                    ended_at: command.get(4)?,
                    outcome: command.get(5)?,
                    stdout: command.get(6)?,
                    stderr: command.get(7)?,
                    truncated: command.get(8)?,
                });
            }
            history.push(JobStep {
                id: step_id,
                state: JobState::parse(&row.get::<_, String>(1)?)?,
                stage: row.get(2)?,
                at: row.get(3)?,
                message: row.get(4)?,
                commands: entries,
            });
        }
        Ok(history)
    }

    pub fn job_cancellation_requested(&self, id: &str) -> CoreResult<bool> {
        let conn = self.writer();
        Ok(conn.query_row(
            "SELECT state IN ('cancelling','cancelled') FROM jobs WHERE id=?1",
            [id],
            |row| row.get(0),
        )?)
    }

    pub fn cancel_job(&self, id: &str) -> CoreResult<Job> {
        self.request_job_cancellation(id, false)
    }

    pub fn request_job_cancellation(&self, id: &str, queued_only: bool) -> CoreResult<Job> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET state=CASE state WHEN 'queued' THEN 'cancelled' ELSE 'cancelling' END,
                progress=CASE state WHEN 'queued' THEN 100 ELSE progress END,updated_at=?2
             WHERE id=?1 AND (state='queued' OR (NOT ?3 AND state='running'))",
            params![id, timestamp()?, queued_only],
        )?;
        drop(conn);
        let job = self
            .get_job(id)?
            .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))?;
        match job.state {
            JobState::Cancelled => Ok(job),
            JobState::Cancelling if !queued_only => Ok(job),
            JobState::Succeeded | JobState::Failed => Err(CoreError::Conflict(
                "A completed job cannot be cancelled.".into(),
            )),
            _ if queued_only => Err(CoreError::Conflict(
                "The job is no longer waiting in the queue.".into(),
            )),
            _ => Err(CoreError::Conflict(
                "This job cannot be stopped safely at its current stage.".into(),
            )),
        }
    }

    /// Mark persisted nonterminal jobs as failed after an unclean exit.
    ///
    /// The caller must ensure that no other MeshHarbor process is using this
    /// store. This deliberately does not resume work or delete partial assets.
    pub fn recover_interrupted_jobs(&self) -> CoreResult<Vec<Job>> {
        self.recover_jobs(None)
    }

    pub fn recover_service_jobs(&self, owner: Option<&str>) -> CoreResult<Vec<Job>> {
        self.recover_jobs(Some(owner))
    }

    /// Empties the command logs of jobs that finished longer than `age` ago. The
    /// jobs, their steps and the commands themselves stay. Returns the commands changed.
    pub fn clear_job_logs(&self, age: Duration) -> CoreResult<usize> {
        let conn = self.writer();
        Ok(conn.execute(
            "UPDATE job_commands SET stdout='',stderr='',truncated=1
             WHERE (stdout<>'' OR stderr<>'') AND step_id IN (
                SELECT job_steps.id FROM job_steps JOIN jobs ON jobs.id=job_steps.job_id
                WHERE jobs.state IN ('succeeded','failed','cancelled') AND jobs.updated_at<?1
             )",
            [timestamp_before(age)?],
        )?)
    }

    /// Counts the jobs that finished longer than `age` ago, and deletes them with
    /// their steps and logs if `confirm` is set. Models and images are not affected.
    ///
    /// Unsuccessful cloud jobs are kept: their record is the only way to retrieve
    /// files that the provider may have finished and charged for.
    pub fn prune_job_history(&self, age: Duration, confirm: bool) -> CoreResult<JobHistoryPrune> {
        const OLD: &str = "state IN ('succeeded','failed','cancelled') AND updated_at<?1";
        const RETRIEVABLE: &str =
            "(state<>'succeeded' AND json_extract(parameters_json,'$.cloud_task_id') IS NOT NULL)";
        let before = timestamp_before(age)?;
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let count = |condition: &str| {
            transaction.query_row(
                &format!("SELECT COUNT(*) FROM jobs WHERE {OLD} AND {condition}"),
                [&before],
                |row| row.get::<_, i64>(0),
            )
        };
        let summary = JobHistoryPrune {
            jobs: count(&format!("NOT {RETRIEVABLE}"))? as u64,
            kept_cloud_jobs: count(RETRIEVABLE)? as u64,
        };
        if confirm {
            transaction.execute(
                &format!("DELETE FROM jobs WHERE {OLD} AND NOT {RETRIEVABLE}"),
                [&before],
            )?;
            transaction.commit()?;
        }
        Ok(summary)
    }

    pub fn active_job_owners(&self) -> CoreResult<Vec<String>> {
        let conn = self.writer();
        let mut statement = conn.prepare(
            "SELECT DISTINCT service_owner FROM jobs WHERE service_owner IS NOT NULL
             AND state IN ('queued','running','validating','cancelling')",
        )?;
        Ok(statement
            .query_map([], |row| row.get(0))?
            .collect::<Result<_, _>>()?)
    }

    pub fn stop_service_jobs(&self, owner: &str) -> CoreResult<()> {
        let conn = self.writer();
        conn.execute(
            "UPDATE jobs SET state=CASE state WHEN 'queued' THEN 'cancelled' ELSE 'cancelling' END,
                progress=CASE state WHEN 'queued' THEN 100 ELSE progress END,updated_at=?2
             WHERE service_owner=?1 AND state IN ('queued','running')",
            params![owner, timestamp()?],
        )?;
        Ok(())
    }

    fn recover_jobs(&self, scope: Option<Option<&str>>) -> CoreResult<Vec<Job>> {
        let mut conn = self.writer();
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let unfinished_jobs = {
            let mut statement = transaction.prepare(
                "SELECT id, state FROM jobs
                 WHERE state IN ('queued','running','validating','cancelling')
                 AND (NOT ?1 OR service_owner IS ?2)
                 ORDER BY created_at ASC, rowid ASC",
            )?;
            let rows = statement.query_map(params![scope.is_some(), scope.flatten()], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        let now = timestamp()?;
        for (id, state) in &unfinished_jobs {
            let error = serde_json::json!({
                "code": "interrupted",
                "message": "This job was unfinished when MeshHarbor last exited. It was not resumed; inspect existing assets before retrying.",
                "previous_state": state,
            });
            transaction.execute(
                "UPDATE jobs SET state='failed',progress=100,error_json=?2,updated_at=?3 WHERE id=?1",
                params![id, error.to_string(), now],
            )?;
            transaction.execute(
                "UPDATE job_commands SET ended_at=?2,outcome='Interrupted'
                 WHERE ended_at IS NULL AND step_id IN (SELECT id FROM job_steps WHERE job_id=?1)",
                params![id, now],
            )?;
        }
        transaction.commit()?;
        drop(conn);
        unfinished_jobs
            .into_iter()
            .map(|(id, _)| {
                self.get_job(&id)?
                    .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))
            })
            .collect()
    }
}

pub(super) fn job_state_from_transaction(
    transaction: &Transaction<'_>,
    id: &str,
) -> CoreResult<JobState> {
    let state = transaction
        .query_row("SELECT state FROM jobs WHERE id=?1", [id], |row| {
            row.get::<_, String>(0)
        })
        .optional()?
        .ok_or_else(|| CoreError::NotFound(format!("Job '{id}' was not found.")))?;
    JobState::parse(&state)
}

/// The time `age` ago, in the text form that records are compared by.
fn timestamp_before(age: Duration) -> CoreResult<String> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| CoreError::Clock)?;
    // Text compares like numbers only at equal length. That holds until 2286.
    Ok(format!("{:013}", now.saturating_sub(age).as_millis()))
}

fn valid_transition(current: &JobState, next: &JobState) -> bool {
    matches!(
        (current, next),
        (
            JobState::Queued,
            JobState::Running | JobState::Cancelled | JobState::Failed
        ) | (
            JobState::Running,
            JobState::Validating | JobState::Failed | JobState::Cancelling | JobState::Cancelled
        ) | (
            JobState::Validating,
            JobState::Succeeded | JobState::Failed | JobState::Cancelling | JobState::Cancelled
        ) | (JobState::Cancelling, JobState::Cancelled | JobState::Failed)
    )
}
