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
            "{}\n{}\n{}\n{}\ndef _generate(args, runtime):",
            include_str!("../mlx_fallback.py"),
            include_str!("../pixal3d_mlx_flow.py"),
            include_str!("../pixal3d_mlx_structure.py"),
            include_str!("../pixal3d_mlx_transformer.py")
        ),
    )?;
    // The wrappers only see fully loaded, cast models. Insert before we
    // indent cache-miss branches, so a cache hit does no kernel setup.
    for (result, model, stage) in [
        ("z_s", "ss_flow", "ss"),
        ("lr_slat", "lr_slat_flow", "lr"),
        ("hr_slat", "hr_slat_flow", "hr"),
        ("tex_slat", "tex_flow", "texture"),
    ] {
        let site = format!("    {result} = flow_euler_sample(");
        replace_once(
            &mut source,
            &site,
            &format!(
                "    _meshharbor_accelerate({model}, args, runtime.job_metadata, '{stage}')\n{site}"
            ),
        )?;
    }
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
    let mut source = wrap_structure(source)?;
    for (stage, model, result, inputs) in [
        (
            "lr",
            "lr_slat_flow",
            "lr_slat",
            "ss_cache, SHAPE_SAMPLER, lr_coords, shape_lr_cond_sparse",
        ),
        (
            "hr",
            "hr_slat_flow",
            "hr_slat",
            "lr_cache, SHAPE_SAMPLER, hr_coords_3d, shape_hr_cond_sparse",
        ),
        (
            "texture",
            "tex_flow",
            "tex_slat",
            "hr_cache, TEX_SAMPLER, hr_coords_3d, tex_cond_sparse",
        ),
    ] {
        wrap_latent(&mut source, stage, model, result, inputs)?;
    }
    Ok(source)
}

fn indent_block(block: &str) -> String {
    block
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| format!("    {line}\n"))
        .collect()
}

// Keep feature projection, coordinate subdivision, token checks, decoding and
// cleanup outside the branch. Only loading and running the DiT is optional.
fn wrap_latent(
    source: &mut String,
    stage: &str,
    model: &str,
    result: &str,
    inputs: &str,
) -> CoreResult<()> {
    let start = format!("    {model} = Pixal3DSLatFlowModel(");
    let end = format!("    del {model}, ");
    if source.matches(&start).count() != 1 || source.matches(&end).count() != 1 {
        return Err(mismatch());
    }
    let from = source.find(&start).ok_or_else(mismatch)?;
    let to = source.find(&end).ok_or_else(mismatch)?;
    let block = source.get(from..to).ok_or_else(mismatch)?;
    let checkpoint = PIXAL_CHECKPOINTS
        .iter()
        .find(|file| file.starts_with("slat_flow_") && block.contains(**file))
        .ok_or_else(mismatch)?;
    if !block.contains(&format!("    {result} = _denormalize_slat("))
        || !block.ends_with(&format!("    cleanup_model({model})\n"))
    {
        return Err(mismatch());
    }
    let indented = indent_block(block);
    let managed = format!(
        "    {stage}_cache = _MeshHarborLatent(
        args, '{stage}', HF_PIXAL3D + '{checkpoint}', {inputs})
    cached = {stage}_cache.read()
    runtime.job_metadata['{stage}_cache_hit'] = cached is not None
    if cached is None:
{indented}        del {model}
        {stage}_cache.save({result})
    else:
        {result} = mx.array(cached)
        del cached
        print('  Reused {stage} latent.', flush=True)
    del "
    );
    source.replace_range(from..to + end.len(), &managed);
    Ok(())
}

// Keep the original sampling and decoding block intact on a miss. Hoist its
// settings so the normal sampler overlay tunes them *before* the lookup.
fn wrap_structure(mut source: String) -> CoreResult<String> {
    const SAMPLER: &str = "    # SS sampler params from Pixal3D pipeline.json
    SS_SAMPLER = dict(steps=args.ss_steps, guidance_strength=7.5, guidance_rescale=0.7,
                      guidance_interval=(0.6, 1.0), rescale_t=5.0)\n";
    const IMPORT: &str = "        from pixalmlx.quantize import quantize_model\n";
    const GRID: &str = "    lr_resolution = 32\n";
    const START: &str = "    ss_load_started = time.perf_counter()";
    const END: &str =
        "    if save_ckpts:\n        save_checkpoint(ckpt_dir, \"ss\", lr_coords=lr_coords)";
    for statement in [SAMPLER, IMPORT, GRID] {
        replace_once(&mut source, statement, "")?;
    }
    let start = source.find(START).ok_or_else(mismatch)?;
    let end = source.find(END).ok_or_else(mismatch)?;
    let block = source.get(start..end).ok_or_else(mismatch)?;
    if !block.contains("    lr_coords = np.argwhere(decoded_ds)") {
        return Err(mismatch());
    }
    let indented = indent_block(block);
    let managed = format!(
        "{SAMPLER}
{GRID}    if args.quantize:
{IMPORT}    ss_cache = _MeshHarborStructure(
        args, SS_SAMPLER, camera_params, ss_cond, HF_PIXAL3D,
        (mx.__version__, image_fingerprint(cond_image), checkpoint_fingerprint(DINOV3_WEIGHTS)))
    lr_coords = ss_cache.read()
    runtime.job_metadata['ss_cache_hit'] = lr_coords is not None
    if lr_coords is None:
{indented}        ss_cache.save(decoded_ds)
    else:
        del ss_cond, ss_neg_cond
        print('  Reused sparse structure grid.', flush=True)

"
    );
    source.replace_range(start..end, &managed);
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str =
        include_str!("../../../../runtimes/pixal3d/mlx/upstream/generate_pixal3d.py");

    #[test]
    fn transformer_overlay_is_scoped_to_the_four_sampler_calls() {
        let source = patch_flows(SOURCE.to_owned()).unwrap();
        assert_eq!(source.matches(", args, runtime.job_metadata, '").count(), 4);
        assert!(source.contains("def _meshharbor_probe("));
        assert!(source.contains("        _meshharbor_accelerate(ss_flow, args, runtime.job_metadata, 'ss')\n        z_s = flow_euler_sample("));
        assert!(source.contains("        _meshharbor_accelerate(tex_flow, args, runtime.job_metadata, 'texture')\n        tex_slat = flow_euler_sample("));
        let site = "    hr_slat = flow_euler_sample(";
        assert!(patch_flows(SOURCE.replace(site, "changed")).is_err());
        assert!(patch_flows(format!("{SOURCE}{site}")).is_err());
    }

    #[test]
    fn latent_hits_bypass_only_sampling_and_keep_effective_settings_and_token_checks() {
        let patched =
            super::super::patch_mlx_samplers(&super::super::patch_mlx_inference(SOURCE).unwrap())
                .unwrap();
        let mut rest = patched.as_str();
        for marker in [
            "    SHAPE_SAMPLER = _meshharbor_tune_sampler(",
            "    lr_cache = _MeshHarborLatent(",
            "        lr_slat_flow = Pixal3DSLatFlowModel(",
            "        lr_cache.save(lr_slat)",
            "    del shape_lr_cond, ",
            "    hr_coords_raw = decoder.upsample(",
            "    _meshharbor_check_tokens(num_tokens, args.max_tokens)",
            "    hr_cache = _MeshHarborLatent(",
            "        hr_slat_flow = Pixal3DSLatFlowModel(",
            "        hr_cache.save(hr_slat)",
            "    del shape_hr_cond, ",
            "    dec_out, dec_coords, shape_subs = shape_decoder(",
            "    TEX_SAMPLER = _meshharbor_tune_sampler(",
            "    texture_cache = _MeshHarborLatent(",
            "        tex_flow = Pixal3DSLatFlowModel(",
            "        texture_cache.save(tex_slat)",
            "    del tex_cond, ",
            "    tex_decoder = SLatDecoder(",
        ] {
            rest = rest
                .split_once(marker)
                .unwrap_or_else(|| panic!("missing {marker}"))
                .1;
        }
        for marker in [
            "    lr_slat_flow = Pixal3DSLatFlowModel(",
            "    hr_slat = _denormalize_slat(",
            "    cleanup_model(tex_flow)",
            "    del tex_flow, ",
        ] {
            assert!(patch_flows(SOURCE.replace(marker, "changed")).is_err());
        }
    }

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
