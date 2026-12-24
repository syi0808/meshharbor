export type AssetKind = 'image' | 'mesh';
export type MeshOperationId = 'mesh.retopology' | 'mesh.retopology_lato2' | 'mesh.cleanup' | 'mesh.voxel_remesh' | 'uv.unwrap' | 'render.optimize' | 'mesh.compress' | 'texture.optimize' | 'mesh.prepare' | 'mesh.repart';

/** A pixel of a view, from its upper left corner. */
export type Click = [x: number, y: number];
export type MeshParameters = Record<string, number | boolean | string | Click[]>;

/** The pictures of a model in which a part is selected. */
export interface RepartViews {
  ready: boolean;
  count: number;
  /** Width and height of every view in pixels. */
  size: number;
}

export interface Artifact {
  id: string;
  kind: string;
  sha256: string;
  byte_size: number;
  mime_type: string;
}

export type LibraryAction = { action: 'rename'; name: string } | { action: 'trash' | 'restore' };

export interface LibraryStatus {
  stored_bytes: number;
  trash_bytes: number;
  trash_count: number;
  pending_deletions: number;
  trash: { id: string; name: string; kind: AssetKind; versions: number; required_by?: string }[];
  next_cursor: string | null;
}

export interface Asset {
  trashed?: boolean;
  id: string;
  name: string;
  kind: AssetKind;
  mime_type: string;
  sha256: string;
  byte_size: number;
  source_asset_id?: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
  artifacts: Artifact[];
  model_version?: number;
  model?: {
    id: string;
    name: string;
    generated: boolean;
    current_asset_id: string;
  };
}

export interface AssetPage {
  items: Asset[];
  next_cursor: string | null;
}

export interface ModelVersion {
  asset_id: string;
  number: number;
  parent_number: number | null;
  operation: string | null;
  created_at: string;
}

export interface ModelVersionPage {
  items: ModelVersion[];
  current_asset_id: string;
  next_before: number | null;
}

export interface Operation {
  id: string;
  title: string;
  category: string;
  summary: string;
  implemented: boolean;
}

export type HuggingFaceAccess = 'not_connected' | 'access_denied' | 'verified';
export type HuggingFaceConnectionStatus = 'not_connected' | 'invalid_token' | 'connected';
export type RuntimeBackendId = `${'pixal3d' | 'trellis2' | 'triposg' | 'trellis-text' | 'geosam2' | 'lato2'}-${'mlx' | 'cuda'}`;
export type HuggingFaceBrowserLogin = { id: string } & (
  | { state: 'preparing' | 'signed_in' | 'cancelled' | 'expired' }
  | { state: 'awaiting_authorization'; user_code: string; expires_in: number }
  | { state: 'failed'; message: string }
);

type GenerationValue = number | string | boolean;
type OptionConditions = Record<string, (GenerationValue | null)[]>;

export interface GenerationParameter {
  id: string;
  label: string;
  description?: string;
  section?: string;
  tuning?: boolean;
  single_view_only?: boolean;
  kind: 'fixed' | 'choice' | 'integer' | 'number' | 'boolean' | 'text';
  default: GenerationValue | null;
  values?: (number | string)[];
  min?: number;
  max?: number;
  max_chars?: number;
  requires?: OptionConditions;
  variants?: {
    when: OptionConditions;
    default?: GenerationValue | null;
    values?: (number | string)[];
    min?: number;
    max?: number;
  }[];
}

export type GenerationInputMode = 'image' | 'text';
export type GenerationInput =
  | { kind: 'image'; asset_id: string }
  | { kind: 'text'; prompt: string };
export type GenerationViewMode = 'single' | 'four' | 'six' | 'custom';
export type PosedViewMode = Exclude<GenerationViewMode, 'single'>;
export type OrbitCamera = { azimuth_degrees: number; elevation_degrees: number; distance: number; fov_degrees: number };
export type PosedGenerationInput = {
  mode: PosedViewMode;
  references: { asset_id: string; camera?: OrbitCamera }[];
};
export type GenerationTuning = Record<string, GenerationValue>;
export type GenerationParameters = {
  seed?: number;
  resolution?: number;
  texture_size?: number;
  target_faces?: number;
  target_vertices?: number;
  tuning?: GenerationTuning;
  view_input?: PosedGenerationInput;
};

export interface GenerationProfile {
  id: string;
  parameters: GenerationParameter[];
  input_modes?: GenerationInputMode[];
  view_modes?: GenerationViewMode[];
  max_views?: number;
}

export interface GenerationModel extends GenerationProfile {
  modelId: string;
  label: string;
  multiviewReady: boolean;
  multiviewInstallable: boolean;
  ready: boolean;
  setupMessage?: string;
  output?: 'textured_glb' | 'geometry_glb';
  input_modes: GenerationInputMode[];
  view_modes: GenerationViewMode[];
  max_views: number;
  cloud?: CloudModel;
}

export type ModelFormat = 'glb' | 'gltf' | 'fbx' | 'obj' | 'stl' | 'usdz' | '3mf';

export interface CloudModel {
  provider: 'tripo' | 'meshy';
  backend_id: string;
  model?: string;
  title: string;
  input_modes?: GenerationInputMode[];
  prompt_max_chars: number;
  output_formats?: ModelFormat[];
  parameters?: Partial<Record<GenerationInputMode, GenerationParameter[]>>;
  connected: boolean;
}

export interface RuntimeInfo {
  status: string;
  platform: string;
  environment: { detecting?: boolean; ready: boolean; python_versions: string[]; uv_found?: boolean; python_versions_found?: string[] };
  operations: string[];
  cloud_models?: CloudModel[];
  model_catalog: Array<{ id: string; title: string; status: string; backend_ids: string[]; category?: 'generation' | 'repart'; output?: 'textured_glb' | 'geometry_glb' }>;
  quadriflow_backend: {
    backend_id: string;
    status: string;
    available: boolean;
    managed: boolean;
    sidecar_source: string | null;
    install_available: boolean;
    message: string;
    next_step: string;
  };
  model_backends: Array<{
    id: string;
    generation?: GenerationProfile | null;
    multiview_ready?: boolean;
    optional_packages?: 'multiview'[];
    ready?: boolean;
    status: string;
    accelerator?: string;
    managed_install?: boolean;
    mesh_to_mesh_ready?: boolean;
    managed_ready?: boolean;
    account_tools_ready?: boolean;
    requires_huggingface_login?: boolean;
    huggingface?: {
      account: HuggingFaceConnectionStatus | 'checking' | 'unavailable';
      model_access: HuggingFaceAccess | 'checking' | 'unavailable';
    };
    host_supported?: boolean;
    validation_level?: string;
    missing?: string[];
    installable: boolean;
    weights_included: boolean;
    downloads_enabled?: boolean;
    environment_ready?: boolean;
    model_files_ready?: boolean;
    models_downloaded?: boolean;
    naf_conversion_required?: boolean;
    conversion_enabled?: boolean;
    runtime_root?: string;
    model_paths?: string[];
    python?: string;
    gated_model_access_required?: boolean;
    license_notice?: string;
    source?: { repository: string; revision: string };
    pixal3d_cache?: {
      local_checkpoints: number;
      reusable_checkpoints: number;
      total_checkpoints: number;
    };
    local_files?: Partial<{
      token_saved: boolean;
      disconnect_available: boolean;
      remove_models_available: boolean;
      credentials_managed: boolean;
      model_files_managed: boolean;
    }>;
  }>;
  notes: string[];
}

export interface Job {
  id: string;
  operation: string;
  state: 'queued' | 'running' | 'validating' | 'succeeded' | 'failed' | 'cancelling' | 'cancelled';
  input_asset_id?: string | null;
  input_asset_name?: string | null;
  parameters?: { input_mode?: GenerationInputMode; backend_id?: string; provider?: CloudModel['provider'];
    cloud_task_id?: string; cloud_conversion_task_id?: string; cloud_asset_id?: string; recovery_of?: string };
  progress: number;
  result?: {
    export_warning?: string;
    asset_id?: string;
    report?: Record<string, unknown>;
    backend_id?: string;
    seed?: number;
    resolution?: number;
    texture_size?: number;
    target_faces?: number;
    elapsed_ms?: number;
  } | null;
  error?: { message?: string } | null;
  created_at: string;
  updated_at: string;
  started_at?: string | null;
  stage?: string | null;
}

export interface JobCommand {
  id: number;
  argv: string[];
  cwd: string | null;
  started_at: string;
  ended_at: string | null;
  outcome: string | null;
  stdout: string;
  stderr: string;
  truncated: boolean;
}

export interface JobStep {
  id: number;
  state: Job['state'];
  stage: string | null;
  at: string;
  message: string | null;
  commands: JobCommand[];
}

export interface SimplificationReport {
  triangles_before: number;
  triangles_after: number;
  target_triangles: number;
  geometric_error: number;
  optimized_primitives: number;
  preserved: string[];
  warnings: string[];
}

export interface ApiErrorBody {
  error?: string;
}



export interface RetopologyPreflight {
  input_vertices: number;
  input_triangles: number;
  solver_vertices: number;
  requested_quads: number | null;
  coincident_boundary_vertices_joined: boolean;
  appearance_projection_required: boolean;
}
