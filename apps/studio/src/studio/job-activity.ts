import { isActiveJob, isGenerationOperation } from './api.ts';
import type { Job } from './types';

export const JOB_PAGE_SIZE = 20;

export function jobStateLabel(state: Job['state']): string {
  return state === 'succeeded' ? 'Complete' : state === 'cancelling' ? 'Stopping'
    : state === 'cancelled' ? 'Stopped' : state[0].toUpperCase() + state.slice(1);
}

export function generationJobName(job: Job, sources: ReadonlyMap<string, string>): string {
  return job.input_asset_name || (job.input_asset_id && sources.get(job.input_asset_id)) || 'New model';
}

const stageLabels: Partial<Record<string, string>> = {
  check_runtime: 'Checking runtime availability',
  prepare_runtime: 'Preparing local runtime',
  prepare_source: 'Checking out pinned source',
  install_dependencies: 'Installing model dependencies',
  download_models: 'Downloading pinned model files',
  verify_models: 'Verifying model files',
  prepare_uv: 'Preparing uv',
  prepare_python: 'Checking existing Python environment',
  install_python: 'Installing managed Python',
  install_account_tools: 'Installing shared Hugging Face tools',
  check_huggingface_login: 'Verifying Hugging Face sign-in',
  create_environment: 'Creating Python environment',
  resolve_dependencies: 'Resolving dependency lock',
  sync_dependencies: 'Synchronizing dependencies',
  verify_environment: 'Verifying Python environment',
  check_model_access: 'Checking gated model access',
  download_weights: 'Reusing cache and downloading weights',
  verify_weights: 'Verifying model files',
  verify_checkpoint: 'Verifying checkpoint checksum',
  convert_checkpoint: 'Converting checkpoint',
  load_image: 'Reading the image',
  find_subject: 'Finding the subject',
  remove_background: 'Cutting out the subject',
  load_mesh: 'Loading source mesh',
  process_mesh: 'Processing mesh',
  clean_up_mesh: 'Cleaning up faces',
  reduce_triangles: 'Reducing triangles',
  optimize_textures: 'Optimizing textures',
  optimize_mesh: 'Optimizing and packing geometry',
  build_lods: 'Building detail levels',
  find_blender: 'Looking for Blender',
  render_views: 'Rendering 12 views in Blender',
  separate_part: 'Separating the part with GeoSAM2',
  voxelize_mesh: 'Rebuilding surface',
  validate_voxel_mesh: 'Checking rebuilt topology',
  prepare_references: 'Preparing reference images',
  send_cloud_reference: 'Uploading reference to provider',
  submit_cloud_task: 'Submitting generation to provider',
  wait_for_cloud_task: 'Waiting for provider',
  submit_cloud_conversion: 'Requesting provider export',
  wait_for_cloud_conversion: 'Waiting for provider export',
  download_cloud_export: 'Downloading provider export',
  download_cloud_model: 'Downloading generated GLB',
  lato2_image_inference: 'Generating LATO.2 geometry',
  lato2_inference: 'Generating LATO.2 topology',
  validate_lato2_topology: 'Validating LATO.2 topology',
  lato2_texture_rebake: 'Rebaking textures on the CPU',
  initialize_model: 'Initializing model',
  preprocess_camera: 'Preparing images and cameras',
  dino_features: 'Extracting image features',
  sparse_structure: 'Building coarse 3D structure',
  shape_lr: 'Generating coarse geometry',
  coordinate_subdivision: 'Subdividing geometry',
  hr_conditioning: 'Preparing high-resolution geometry',
  shape_hr: 'Refining geometry',
  shape_decode: 'Decoding geometry',
  texture_conditioning: 'Preparing textures',
  texture_flow: 'Generating textures',
  texture_decode: 'Decoding textures',
  background_removal: 'Removing the background',
  mesh_conditioning: 'Reading the source shape',
  vertex_flow: 'Generating vertices',
  vertex_decode: 'Decoding vertices',
  topology_flow: 'Generating topology',
  topology_decode: 'Connecting vertices',
  text_conditioning: 'Encoding text prompt',
  generate_structure: 'Building coarse 3D structure',
  generate_latents: 'Generating shape latents',
  generate_mesh: 'Generating mesh',
  mesh_export: 'Exporting geometry GLB',
  pbr_export: 'Baking textures and exporting GLB',
  validate_output: 'Validating generated GLB',
  save_model: 'Saving model to inventory',
};

export function jobStepLabel(stage: string): string {
  return stageLabels[stage] ?? stage.replaceAll('_', ' ');
}

export function jobStage(job: Job): string {
  switch (job.state) {
    case 'queued': return 'Waiting for an engine slot';
    case 'validating': return 'Finalizing result';
    case 'cancelling': return isGenerationOperation(job.operation) ? 'Stopping generation worker'
      : job.operation.startsWith('runtime.') ? 'Stopping runtime worker' : 'Stopping at a safe checkpoint';
    case 'succeeded': return 'Finished';
    case 'failed': return 'Stopped with an error';
    case 'cancelled': return 'Stopped';
    case 'running':
      if (job.stage) return jobStepLabel(job.stage);
      if (isGenerationOperation(job.operation)) return 'Preparing generation';
      if (job.operation.includes('install_models')) return 'Checking cache and downloading weights';
      if (job.operation.endsWith('install_multiview')) return 'Checking cache and downloading multiview weights';
      if (job.operation.endsWith('_setup') || job.operation.endsWith('.setup')) return 'Setting up local runtime';
      return 'Processing model';
  }
}

export function lastGenerationStage(job: Job): string | undefined {
  return isGenerationOperation(job.operation) && job.stage ? jobStepLabel(job.stage) : undefined;
}

/** How far the current stage is, from 0 to 100, for a stage that counts its steps. */
export function stagePercent(job: Job): number | null {
  const progress = job.state === 'running' ? job.stage_progress : null;
  return progress && progress.total > 0 ? Math.min(100, Math.round(progress.done / progress.total * 100)) : null;
}

/** The time that a running job still needs, from earlier jobs of its kind. */
export function remainingTime(job: Job, now: number): string | null {
  if (job.state !== 'running' || job.expected_end === undefined) return null;
  const left = job.expected_end - now;
  if (left < 5000) return 'Almost done';
  return left < 60_000 ? 'Less than a minute left' : `About ${Math.round(left / 60_000)} min left`;
}

function timestamp(value: string | null | undefined): number | null {
  return value && /^\d+$/.test(value) && Number.isSafeInteger(Number(value)) ? Number(value) : null;
}

export function formatDuration(milliseconds: number): string {
  const seconds = Math.floor(Math.max(0, milliseconds) / 1000);
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor(seconds / 3600) % 24;
  const minutes = Math.floor(seconds / 60) % 60;
  if (days) return `${days}d ${hours}h`;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${seconds % 60}s`;
  return `${seconds}s`;
}

export function jobTiming(job: Job, now: number): { label: string; duration: string; queuedFor?: string } {
  const created = timestamp(job.created_at);
  const started = timestamp(job.started_at);
  const end = isActiveJob(job) ? now : timestamp(job.updated_at);
  const start = started ?? created;
  return {
    label: job.state === 'queued' || (job.state === 'cancelled' && started === null)
      ? 'Queue time' : started === null ? 'Since submitted' : 'Elapsed',
    duration: end === null || start === null ? 'Unavailable' : formatDuration(end - start),
    queuedFor: started !== null && created !== null && started - created >= 1000
      ? formatDuration(started - created) : undefined,
  };
}

export function mergeJobRecords(primary: Job[], secondary: Job[]): Job[] {
  const jobs = new Map(primary.map(job => [job.id, job]));
  for (const job of secondary) {
    const prior = jobs.get(job.id);
    if (prior && isActiveJob(prior) && isActiveJob(job) && prior.state !== job.state
      && (prior.state === 'cancelling' || job.state === 'cancelling')) {
      if (job.state === 'cancelling') jobs.set(job.id, job);
      continue;
    }
    if (!prior || (isActiveJob(prior) === isActiveJob(job)
      ? Number(job.updated_at) > Number(prior.updated_at)
      : !isActiveJob(job))) jobs.set(job.id, job);
  }
  return [...jobs.values()].sort((left, right) =>
    Number(isActiveJob(right)) - Number(isActiveJob(left))
    || Number(right.updated_at) - Number(left.updated_at)
    || right.id.localeCompare(left.id));
}
