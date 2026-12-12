//! One contiguous prefix of the last successful MLX sampling chain. The worker
//! verifies each dependency tag against the effective inputs and parent output.
//! These records are never saved in the library or shared between engines.
use std::{fs, io::Read, path::Path, sync::Mutex};

const STAGES: [&str; 4] = ["structure", "lr", "hr", "texture"];
const TAG: usize = 32;
const MASK: usize = TAG + 32 * 32 * 32 / 8;
const ROW: usize = 32 * size_of::<f32>();
const MAX_LATENT: usize = TAG + 32 * 32 * 32 * ROW;

#[derive(Default)]
struct Chain {
    reference: String,
    records: Vec<Vec<u8>>,
}

#[derive(Default)]
pub(crate) struct MlxSampleCache(Mutex<Chain>);

impl MlxSampleCache {
    pub(super) fn stage(&self, reference: &str, work_dir: &Path, mut budget: u64) {
        let Ok(cache) = self.0.lock() else { return };
        if cache.reference != reference {
            return;
        }
        for (name, record) in STAGES.iter().zip(&cache.records) {
            if record.len() as u64 > budget
                || fs::write(work_dir.join(format!("{name}.previous")), record).is_err()
            {
                break;
            }
            budget -= record.len() as u64;
        }
    }

    /// Called only after committing the generated asset. Hits produce no new
    /// files. A replacement invalidates the old suffix, never the prefix.
    pub(super) fn remember(&self, reference: &str, work_dir: &Path, mut budget: u64) {
        let Ok(mut cache) = self.0.lock() else { return };
        for (index, name) in STAGES.iter().enumerate() {
            let path = work_dir.join(format!("{name}.next"));
            if let Some(bytes) = read_record(&path, index, budget) {
                if index == 0 {
                    cache.reference = reference.to_owned();
                }
                cache.records.truncate(index);
                cache.records.push(bytes);
            } else if cache.reference != reference || cache.records.len() <= index {
                break;
            }
            let Some(left) = budget.checked_sub(cache.records[index].len() as u64) else {
                break;
            };
            budget = left;
        }
    }
}

fn read_record(path: &Path, index: usize, budget: u64) -> Option<Vec<u8>> {
    let meta = path.symlink_metadata().ok()?;
    let size = usize::try_from(meta.len()).ok()?;
    if !meta.is_file() || meta.len() > budget {
        return None;
    }
    if index == 0 {
        if size != MASK {
            return None;
        }
    } else if !(TAG + ROW..=MAX_LATENT).contains(&size) || !(size - TAG).is_multiple_of(ROW) {
        return None;
    }
    let mut bytes = vec![0; size];
    fs::File::open(path).ok()?.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn directory() -> super::super::WorkDir {
        let dir = super::super::WorkDir(
            std::env::temp_dir().join(format!("meshharbor-ss-{}", uuid::Uuid::new_v4())),
        );
        fs::create_dir(&dir.0).unwrap();
        dir
    }

    #[test]
    fn one_record_is_isolated_by_engine_and_asset_and_bad_writes_do_not_evict_it() {
        let dir = directory();
        let root = dir.0.as_path();
        let cache = MlxSampleCache::default();
        let previous = root.join("structure.previous");
        let next = root.join("structure.next");
        fs::write(&next, [5; MASK]).unwrap();
        cache.remember("one", root, u64::MAX);
        MlxSampleCache::default().stage("one", root, u64::MAX);
        cache.stage("two", root, u64::MAX);
        assert!(!previous.exists());
        for size in [0, MASK - 1, MASK + 1] {
            fs::write(&next, vec![7; size]).unwrap();
            cache.remember("two", root, u64::MAX);
        }
        cache.stage("one", root, u64::MAX);
        assert_eq!(fs::read(&previous).unwrap(), [5; MASK]);
        fs::remove_file(&previous).unwrap();
        fs::write(&next, [8; MASK]).unwrap();
        cache.remember("two", root, u64::MAX);
        cache.stage("one", root, u64::MAX);
        assert!(!previous.exists());
        cache.stage("two", root, u64::MAX);
        assert_eq!(fs::read(&previous).unwrap(), [8; MASK]);
    }

    #[test]
    fn stage_only_a_contiguous_prefix_that_fits_the_request() {
        let dir = directory();
        let cache = MlxSampleCache::default();
        let size = TAG + 2 * ROW;
        fs::write(dir.0.join("structure.next"), [1; MASK]).unwrap();
        for stage in &STAGES[1..] {
            fs::write(dir.0.join(format!("{stage}.next")), vec![2; size]).unwrap();
        }
        cache.remember("image", &dir.0, u64::MAX);
        for (budget, count) in [
            (0, 0),
            (MASK - 1, 0),
            (MASK, 1),
            (MASK + 2 * size - 1, 2),
            (MASK + 3 * size, 4),
        ] {
            let job = directory();
            cache.stage("image", &job.0, budget as u64);
            for (i, name) in STAGES.iter().enumerate() {
                assert_eq!(job.0.join(format!("{name}.previous")).is_file(), i < count);
            }
        }
        // A texture-only update preserves both shape records. A new HR without
        // a valid texture drops the old texture, but keeps the LR prefix.
        let update = directory();
        fs::write(update.0.join("texture.next"), vec![3; size]).unwrap();
        cache.remember("image", &update.0, u64::MAX);
        cache.stage("image", &update.0, u64::MAX);
        assert_eq!(
            fs::read(update.0.join("texture.previous")).unwrap(),
            vec![3; size]
        );
        let update = directory();
        fs::write(update.0.join("hr.next"), vec![4; size]).unwrap();
        fs::write(update.0.join("texture.next"), [0; TAG]).unwrap();
        cache.remember("image", &update.0, u64::MAX);
        cache.stage("image", &update.0, u64::MAX);
        assert_eq!(
            fs::read(update.0.join("lr.previous")).unwrap(),
            vec![2; size]
        );
        assert_eq!(
            fs::read(update.0.join("hr.previous")).unwrap(),
            vec![4; size]
        );
        assert!(!update.0.join("texture.previous").exists());
    }

    #[test]
    fn latent_records_require_whole_bounded_rows_and_the_same_reference() {
        let dir = directory();
        let cache = MlxSampleCache::default();
        let path = dir.0.join("lr.next");
        for size in [TAG, TAG + ROW - 1, TAG + ROW + 1, MAX_LATENT + ROW] {
            fs::File::create(&path)
                .unwrap()
                .set_len(size as u64)
                .unwrap();
            assert!(read_record(&path, 1, u64::MAX).is_none());
        }
        fs::write(dir.0.join("structure.next"), [5; MASK]).unwrap();
        fs::write(&path, [7; TAG + ROW]).unwrap();
        cache.remember("one", &dir.0, MASK as u64);
        fs::remove_file(dir.0.join("structure.next")).unwrap();
        cache.remember("two", &dir.0, u64::MAX);
        cache.stage("one", &dir.0, u64::MAX);
        assert!(dir.0.join("structure.previous").is_file());
        assert!(!dir.0.join("lr.previous").exists());
    }
}
