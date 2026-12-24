//! Estimates how long a running job still needs from the stages of the last
//! similar job that succeeded.

use rusqlite::{Connection, OptionalExtension, params};

use super::{CoreResult, Job, JobState, StageProgress, timestamp};

struct Stage {
    name: String,
    milliseconds: u64,
}

/// Set the remaining time and the overall progress of a running job.
pub(super) fn add(connection: &Connection, job: &mut Job) -> CoreResult<()> {
    let (JobState::Running, Some(current)) = (&job.state, job.stage.as_deref()) else {
        return Ok(());
    };
    let Some(earlier) = similar_job(connection, job)? else {
        return Ok(());
    };
    let stages = stages(connection, &earlier)?;
    let started = connection
        .query_row(
            "SELECT CAST(at AS INTEGER) FROM job_steps WHERE job_id=?1 ORDER BY id DESC LIMIT 1",
            [&job.id],
            |row| row.get::<_, i64>(0),
        )
        .optional()?;
    let (Some(started), Ok(now), Ok(reported), Ok(begun)) = (
        started,
        timestamp()?.parse::<i64>(),
        job.updated_at.parse::<i64>(),
        job.started_at.as_deref().unwrap_or_default().parse::<i64>(),
    ) else {
        return Ok(());
    };
    let time = StageTime {
        elapsed: (now - started).max(0) as u64,
        reported: (reported - started).max(0) as u64,
        progress: job.stage_progress,
    };
    if let Some(remaining) = remaining(&stages, current, time) {
        let elapsed = (now - begun).max(0) as u64;
        job.remaining_ms = Some(remaining);
        // The first 5 and the last 10 percent are for starting and saving.
        job.progress = 5 + (85 * elapsed / (elapsed + remaining).max(1)) as u8;
    }
    Ok(())
}

/// The last job that did the same with the same settings, or else with the same
/// backend.
fn similar_job(connection: &Connection, job: &Job) -> CoreResult<Option<String>> {
    let setting = |name: &str| job.parameters.get(name).map(ToString::to_string);
    Ok(connection
        .prepare_cached(
            "SELECT id FROM jobs
             WHERE operation=?1 AND state='succeeded'
                 AND parameters_json->'$.backend_id' IS ?2
                 AND parameters_json->'$.input_mode' IS ?3
             ORDER BY parameters_json->'$.tuning' IS ?4 DESC, updated_at DESC LIMIT 1",
        )?
        .query_row(
            params![
                job.operation,
                setting("backend_id"),
                setting("input_mode"),
                setting("tuning"),
            ],
            |row| row.get(0),
        )
        .optional()?)
}

fn stages(connection: &Connection, job_id: &str) -> CoreResult<Vec<Stage>> {
    let mut statement = connection.prepare_cached(
        "SELECT stage, next - CAST(at AS INTEGER) FROM (
            SELECT id, stage, at, CAST(LEAD(at) OVER (ORDER BY id) AS INTEGER) AS next
            FROM job_steps WHERE job_id=?1
         ) WHERE stage IS NOT NULL AND next IS NOT NULL ORDER BY id",
    )?;
    let stages = statement.query_map([job_id], |row| {
        Ok(Stage {
            name: row.get(0)?,
            milliseconds: row.get::<_, i64>(1)?.max(0) as u64,
        })
    })?;
    Ok(stages.collect::<Result<_, _>>()?)
}

struct StageTime {
    /// Milliseconds since the current stage started.
    elapsed: u64,
    /// When it last reported its progress, counted from its start.
    reported: u64,
    progress: Option<StageProgress>,
}

fn remaining(stages: &[Stage], current: &str, time: StageTime) -> Option<u64> {
    let position = stages.iter().rposition(|stage| stage.name == current)?;
    let later = stages[position + 1..]
        .iter()
        .map(|stage| stage.milliseconds)
        .sum::<u64>();
    let whole = match time.progress {
        // The stage's own speed is a better guide than an earlier job.
        Some(StageProgress { done, total }) if done > 0 => {
            time.reported * u64::from(total) / u64::from(done)
        }
        _ => stages[position].milliseconds,
    };
    Some(later + whole.saturating_sub(time.elapsed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Store, store::tests::temp_dir};
    use serde_json::json;

    #[test]
    fn the_remaining_time_uses_the_current_stage_and_later_ones() {
        let stages =
            [("load", 1000), ("sample", 8000), ("export", 2000)].map(|(name, milliseconds)| {
                Stage {
                    name: name.into(),
                    milliseconds,
                }
            });
        let at = |stage, elapsed, reported, progress: Option<(u32, u32)>| {
            let progress = progress.map(|(done, total)| StageProgress { done, total });
            let time = StageTime {
                elapsed,
                reported,
                progress,
            };
            remaining(&stages, stage, time)
        };
        assert_eq!(at("sample", 3000, 0, None), Some(7000));
        // One of four steps took 5 s, so this run is slower than the last.
        assert_eq!(at("sample", 6000, 5000, Some((1, 4))), Some(16_000));
        assert_eq!(at("export", 9000, 0, None), Some(0));
        assert_eq!(at("other", 0, 0, None), None);
    }

    #[test]
    fn a_running_job_is_compared_with_the_last_similar_one() {
        let root = temp_dir();
        let store = Store::open(&root).unwrap();
        let parameters = |backend: &str| json!({"backend_id": backend, "input_mode": "image"});
        let run = |backend: &str| {
            let job = store
                .create_running_job("model.generate", None, &parameters(backend))
                .unwrap();
            store.update_running_job_stage(&job.id, "sample").unwrap();
            job.id
        };
        let first = run("one");
        assert_eq!(store.get_job(&first).unwrap().unwrap().remaining_ms, None);
        store.update_running_job_stage(&first, "export").unwrap();
        store.finish_job(&first, Ok(json!({}))).unwrap();
        // As if exporting had taken a minute.
        store
            .writer()
            .execute(
                "UPDATE job_steps SET at=CAST(at AS INTEGER)+60000 WHERE job_id=?1 AND state<>'running'",
                [&first],
            )
            .unwrap();

        let second = run("one");
        store.update_running_job_progress(&second, 1, 4).unwrap();
        let job = store.get_job(&second).unwrap().unwrap();
        assert_eq!(
            job.stage_progress,
            Some(StageProgress { done: 1, total: 4 })
        );
        let remaining = job.remaining_ms.unwrap();
        assert!((59_000..70_000).contains(&remaining), "{remaining}");
        assert!((5..10).contains(&job.progress), "{}", job.progress);
        store.update_running_job_stage(&second, "export").unwrap();
        let job = store.get_job(&second).unwrap().unwrap();
        assert_eq!(job.stage_progress, None);

        let other = run("two");
        assert_eq!(store.get_job(&other).unwrap().unwrap().remaining_ms, None);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
