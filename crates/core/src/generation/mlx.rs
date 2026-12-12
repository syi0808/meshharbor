//! Source overlays for the pinned MLX worker. Only the disposable per-job
//! entrypoint is changed, never the bundled source or Python packages.
use crate::{CoreError, CoreResult, huggingface_download::PIXAL_CHECKPOINTS};

fn mismatch() -> CoreError {
    CoreError::OperationUnavailable(
        "Pinned Pixal3D entrypoint no longer matches the reviewed flow and structure stages."
            .into(),
    )
}

fn replace_once(source: &mut String, from: &str, to: &str) -> CoreResult<()> {
    if source.matches(from).count() != 1 {
        return Err(mismatch());
    }
    *source = source.replacen(from, to, 1);
    Ok(())
}

pub(super) fn patch_flows(mut source: String) -> CoreResult<String> {
    // The DiTs have linear weights only. Convolutional decoders need separate
    // layout handling and must continue to use the upstream streaming loader.
    for file in PIXAL_CHECKPOINTS.iter().filter(|s| s.contains("_flow_")) {
        let call = format!(r#"load_weights(model, HF_PIXAL3D + "{file}","#);
        replace_once(
            &mut source,
            &call,
            &call.replace("load_weights", "_meshharbor_load_flow"),
        )?;
    }
    replace_once(
        &mut source,
        "def _generate(args, runtime):",
        &format!(
            "{}\ndef _generate(args, runtime):",
            include_str!("../pixal3d_mlx_flow.py")
        ),
    )?;
    // Retain=False on the SS flow. Once z_s is evaluated the decoder only
    // consumes the latent, so release the 1.3B weights before its allocations.
    replace_once(
        &mut source,
        "    ss_flow = Pixal3DSparseStructureFlowModel(",
        "    ss_load_started = time.perf_counter()\n    ss_flow = Pixal3DSparseStructureFlowModel(",
    )?;
    replace_once(
        &mut source,
        "    mx.eval(z_s)\n",
        "    mx.eval(z_s)
    ss_decode_started = time.perf_counter()
    runtime.job_metadata['ss_load_ms'] = round((t0 - ss_load_started) * 1000)
    runtime.job_metadata['ss_sample_ms'] = round((ss_decode_started - t0) * 1000)
    del ss_flow, ss_cond, ss_neg_cond
",
    )?;
    replace_once(
        &mut source,
        "    cleanup_model(ss_flow, ss_dec)\n    del ss_flow, ss_dec, ss_cond, ss_neg_cond",
        "    runtime.job_metadata['ss_decode_ms'] = round((time.perf_counter() - ss_decode_started) * 1000)
    cleanup_model(ss_dec)
    del ss_dec",
    )?;
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str =
        include_str!("../../../../runtimes/pixal3d/mlx/upstream/generate_pixal3d.py");

    #[test]
    fn only_flow_models_use_the_native_loader_and_structure_dies_before_decode() {
        let patched = patch_flows(SOURCE.to_owned()).unwrap();
        assert_eq!(
            patched
                .matches("lambda model: _meshharbor_load_flow(")
                .count(),
            4
        );
        assert_eq!(patched.matches("lambda model: load_weights(").count(), 4);
        let release = patched.find("del ss_flow,").unwrap();
        assert!(patched.find("mx.eval(z_s)").unwrap() < release);
        assert!(release < patched.find("ss_dec = SparseStructureDecoder()").unwrap());
        for site in [
            "mx.eval(z_s)",
            "cleanup_model(ss_flow, ss_dec)",
            PIXAL_CHECKPOINTS[0],
        ] {
            assert!(patch_flows(SOURCE.replace(site, "changed")).is_err());
        }
    }
}
