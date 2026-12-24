//! Optional, bounded projection of worker reports. Never retain raw arguments,
//! paths, provider data, device identifiers or free-form output in library metadata.
use std::{fs, io::Read, path::Path};

use serde_json::{Value, json};

pub(super) fn read(directory: &Path, backend: &str) -> Option<Value> {
    let (name, schema) = match backend {
        "pixal3d-mlx" => ("runtime.json", "pixal3d.runtime.v1"),
        "pixal3d-cuda" => ("report.json", "pixalcuda.runtime.v1"),
        _ => return None,
    };
    let path = directory.join(name);
    let meta = path.symlink_metadata().ok()?;
    const LIMIT: u64 = 256 * 1024;
    if !meta.is_file() || meta.len() > LIMIT {
        return None;
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    let report: Value = serde_json::from_slice(&bytes).ok()?;
    if report["schema"] != schema || report["status"] != "complete" {
        return None;
    }
    project(&report, backend == "pixal3d-mlx")
}

fn project(report: &Value, mlx: bool) -> Option<Value> {
    let mut result = json!({"stages_ms": {}});
    let (label, duration) = if mlx {
        ("stage", "seconds")
    } else {
        ("name", "elapsed_seconds")
    };
    for row in report["stages"].as_array()? {
        let name = row[label].as_str()?;
        if !matches!(
            name,
            "preprocess_and_camera"
                | "sparse_structure"
                | "lr_conditioning_and_shape"
                | "coordinate_subdivision"
                | "hr_conditioning_and_shape"
                | "shape_decode_and_mesh"
                | "texture_sampling"
                | "texture_decode_and_export"
                | "normal_correction"
                | "preprocess_camera"
                | "dino_features"
                | "shape_lr"
                | "hr_conditioning"
                | "texture_conditioning"
                | "shape_hr"
                | "shape_decode"
                | "texture_flow"
                | "texture_decode"
                | "pbr_export"
        ) {
            continue;
        }
        let seconds = row[duration].as_f64().filter(|s| *s >= 0.)?;
        result["stages_ms"][name] = json!((seconds * 1000.).round() as u64);
        if !mlx {
            for key in ["peak_allocated_bytes", "peak_reserved_bytes"] {
                if let Some(value) = row[key].as_u64() {
                    result[key] = json!(value.max(result[key].as_u64().unwrap_or(0)));
                }
            }
        }
    }
    if mlx {
        for key in [
            "ss_cache_hit",
            "lr_cache_hit",
            "hr_cache_hit",
            "texture_cache_hit",
            "ss_fused_qk",
            "ss_paired_ffn",
            "lr_fused_qk",
            "hr_fused_qk",
            "texture_fused_qk",
        ] {
            if let Some(enabled) = report["job"][key].as_bool() {
                result[key] = json!(enabled);
            }
        }
        for key in [
            "peak_mlx_bytes",
            "model_loads",
            "model_cache_hits",
            "feature_cache_hits",
        ] {
            if let Some(value) = report[key].as_u64() {
                result[key] = json!(value);
            }
        }
        for key in [
            "hr_tokens",
            "ss_steps",
            "ss_load_ms",
            "ss_sample_ms",
            "ss_decode_ms",
            "lr_steps",
            "hr_steps",
            "texture_steps",
            "lr_sample_ms",
            "hr_sample_ms",
            "texture_sample_ms",
            "mesh_extract_ms",
            "mesh_cleanup_ms",
            "uv_unwrap_ms",
            "mesh_wait_ms",
        ] {
            if let Some(value) = report["job"][key].as_u64() {
                result[key] = json!(value);
            }
        }
    }
    if let Some(degrees) = report["job"]["estimated_fov_degrees"]
        .as_f64()
        .filter(|degrees| (0. ..180.).contains(degrees))
    {
        result["estimated_fov_degrees"] = json!(degrees);
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_hits_are_optional_boolean_mlx_fields_only() {
        let report = json!({"stages": [], "job": {
            "lr_cache_hit": true, "hr_cache_hit": false, "texture_cache_hit": "unknown"
        }});
        assert_eq!(
            project(&report, true).unwrap(),
            json!({"stages_ms": {}, "lr_cache_hit": true, "hr_cache_hit": false})
        );
        assert_eq!(project(&report, false).unwrap(), json!({"stages_ms": {}}));
    }

    #[test]
    fn summaries_exclude_raw_inputs_and_keep_memory_counters_separate() {
        let mlx = json!({
            "job": {
                "image": "/private/input", "ss_cache_hit": false,
                "ss_fused_qk": true, "ss_paired_ffn": true, "hr_fused_qk": false,
                "hr_tokens": 123, "ss_sample_ms": 321,
                "ss_load_ms": "/private", "lr_fused_qk": "private"
            },
            "peak_mlx_bytes": 42,
            "stages": [
                {"stage": "sparse_structure", "seconds": 1.2341},
                {"stage": "private data", "seconds": 2}
            ]
        });
        assert_eq!(
            project(&mlx, true).unwrap(),
            json!({
                "stages_ms": {"sparse_structure": 1234}, "peak_mlx_bytes": 42,
                "ss_cache_hit": false, "ss_fused_qk": true, "ss_paired_ffn": true,
                "hr_fused_qk": false, "hr_tokens": 123, "ss_sample_ms": 321
            })
        );
        let cuda = json!({"identity":{"path":"private"},"stages":[
            {"name":"shape_lr","elapsed_seconds":0.5,"peak_allocated_bytes":20,"peak_reserved_bytes":40},
            {"name":"shape_hr","elapsed_seconds":1.0,"peak_allocated_bytes":25,"peak_reserved_bytes":35}]});
        assert_eq!(
            project(&cuda, false).unwrap(),
            json!({"stages_ms":{"shape_lr":500,"shape_hr":1000},"peak_allocated_bytes":25,"peak_reserved_bytes":40})
        );
    }
}
