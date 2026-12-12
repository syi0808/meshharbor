//! One cache entry per running engine, not a persistent library or model file.
//! Only the same reference may see the previous mask. The worker checks its
//! dependency fingerprint and checksum before interpreting any occupancy bits.
use std::{fs, io::Read, path::Path, sync::Mutex};

const RECORD_BYTES: usize = 32 + 32 * 32 * 32 / 8;

#[derive(Default)]
pub(crate) struct StructureCache(Mutex<Option<(String, Vec<u8>)>>);

impl StructureCache {
    pub(super) fn stage(&self, reference: &str, work_dir: &Path) {
        if let Ok(cache) = self.0.lock()
            && let Some((id, bytes)) = cache.as_ref()
            && id == reference
        {
            let _ = fs::write(work_dir.join("structure.previous"), bytes);
        }
    }

    /// Never publish speculative output from cancelled or failed jobs.
    pub(super) fn remember(&self, reference: &str, work_dir: &Path) {
        let path = work_dir.join("structure.next");
        if !path
            .symlink_metadata()
            .is_ok_and(|meta| meta.is_file() && meta.len() == RECORD_BYTES as u64)
        {
            return;
        }
        let mut bytes = vec![0; RECORD_BYTES];
        if fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut bytes))
            .is_ok()
            && let Ok(mut cache) = self.0.lock()
        {
            *cache = Some((reference.to_owned(), bytes));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_record_is_isolated_by_engine_and_asset_and_bad_writes_do_not_evict_it() {
        let dir = super::super::WorkDir(
            std::env::temp_dir().join(format!("meshharbor-ss-{}", uuid::Uuid::new_v4())),
        );
        let root = dir.0.as_path();
        fs::create_dir(root).unwrap();
        let cache = StructureCache::default();
        let previous = root.join("structure.previous");
        let next = root.join("structure.next");
        fs::write(&next, [5; RECORD_BYTES]).unwrap();
        cache.remember("one", root);
        StructureCache::default().stage("one", root);
        cache.stage("two", root);
        assert!(!previous.exists());
        for size in [0, RECORD_BYTES - 1, RECORD_BYTES + 1] {
            fs::write(&next, vec![7; size]).unwrap();
            cache.remember("two", root);
        }
        cache.stage("one", root);
        assert_eq!(fs::read(&previous).unwrap(), [5; RECORD_BYTES]);
        fs::remove_file(&previous).unwrap();
        fs::write(&next, [8; RECORD_BYTES]).unwrap();
        cache.remember("two", root);
        cache.stage("one", root);
        assert!(!previous.exists());
        cache.stage("two", root);
        assert_eq!(fs::read(&previous).unwrap(), [8; RECORD_BYTES]);
    }
}
