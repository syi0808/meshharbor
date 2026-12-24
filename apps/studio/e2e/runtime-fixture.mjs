/** The environment that all model backends share, as the engine reports it. */
export const modelEnvironment = overrides => ({
  ready: true, detecting: false, python_version: '3.13', python_found: true, uv_found: true, ...overrides,
});

/** A backend that is not installed yet and can be, unless the overrides say otherwise. */
export function backend(id, overrides = {}) {
  const ready = overrides.ready ?? false;
  const { local_files, model_cache, huggingface, ...fields } = overrides;
  return {
    id, accelerator: id.endsWith('-cuda') ? 'cuda' : 'mlx',
    ready, status: ready ? 'ready' : 'environment_required', installable: true,
    environment_ready: ready, models_downloaded: ready, missing: [],
    gated_model_access_required: false, mesh_to_mesh_ready: false,
    optional_packages: [], installed_packages: [],
    license_notice: '', model_paths: [], python: '', runtime_root: '',
    ...fields,
    model_cache: { local_checkpoints: 0, reusable_checkpoints: 0, total_checkpoints: 0, ...model_cache },
    local_files: {
      credentials_managed: true, disconnect_available: false, model_files_managed: true,
      remove_models_available: false, token_saved: false, ...local_files,
    },
    huggingface: { account: 'connected', model_access: 'verified', ...huggingface },
  };
}

/** The answer of `/api/v1/runtime`. */
export const runtimeReport = overrides => ({
  platform: 'macos', status: 'ready_for_mesh_operations', notes: [], operations: [],
  environment: modelEnvironment(), model_catalog: [], model_backends: [], cloud_models: [], ...overrides,
});

/** A model of the catalog. */
export const catalogModel = (id, title, backend_ids, category = 'generation') => ({ id, title, backend_ids, category });
