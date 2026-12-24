import type { ApiErrorBody, Artifact, Asset, AssetKind, AssetPage, BlenderTransfer, CloudModel, GenerationInput, GenerationParameters, HuggingFaceAccess, HuggingFaceBrowserLogin, HuggingFaceConnectionStatus, Job, JobStep, LibraryAction, LibraryStatus, MeshComparison, MeshOperationId, MeshParameters, ModelFormat, ModelVersionPage, Operation, OptionalPackage, RepartParameters, RepartViews, RetopologyPreflight, RuntimeBackendId, RuntimeInfo } from './types';
import { forgetApiToken, loadApiToken, saveApiToken } from './api-token.ts';
import { SubmissionKeys } from './submission-keys.ts';

export interface AssetPageFilters {
  query?: string;
  kind?: AssetKind;
  derived?: boolean;
  modelsOnly?: boolean;
}

export function quadTopologyArtifact(asset: Asset | null): Artifact | undefined {
  return asset?.artifacts.find((entry) => entry.kind === 'quad_topology' || entry.kind === 'quad_obj');
}

export interface AssetComparisonPair {
  inputAssetId: string;
  resultAssetId: string;
}

export type AssetComparisonSide = 'source' | 'result';

export function assetComparisonPairFromJob(
  job: Job,
  resultAsset: Asset | null,
): AssetComparisonPair | null {
  const inputAssetId = job.input_asset_id;
  const resultAssetId = job.result?.asset_id;
  if (!inputAssetId || !resultAssetId || !resultAsset || resultAsset.id !== resultAssetId
    || resultAssetId === inputAssetId
    || resultAsset.source_asset_id !== inputAssetId) {
    return null;
  }
  return { inputAssetId, resultAssetId };
}

export function assetComparisonPairForSelection(
  assets: readonly Asset[],
  selectedAssetId: string | null,
  pinnedPair: AssetComparisonPair | null,
  activeJobInputAssetId: string | null = null,
): AssetComparisonPair | null {
  if (!selectedAssetId || selectedAssetId === activeJobInputAssetId) return null;
  if (pinnedPair
    && (pinnedPair.inputAssetId === selectedAssetId || pinnedPair.resultAssetId === selectedAssetId)) {
    return pinnedPair;
  }

  const selected = assets.find((asset) => asset.id === selectedAssetId);
  if (!selected) return null;
  if (selected.source_asset_id) {
    return { inputAssetId: selected.source_asset_id, resultAssetId: selected.id };
  }

  const result = assets.find((asset) => asset.id !== selected.id && asset.source_asset_id === selected.id);
  return result ? { inputAssetId: selected.id, resultAssetId: result.id } : null;
}

export function assetComparisonTarget(
  pair: AssetComparisonPair,
  side: AssetComparisonSide,
): string {
  return side === 'source' ? pair.inputAssetId : pair.resultAssetId;
}

export function shouldAutoSelectComparisonResult(
  pair: AssetComparisonPair | null,
  selectedAssetId: string | null,
): boolean {
  return pair !== null && selectedAssetId === pair.inputAssetId;
}

export async function resolveComparisonAsset(
  pair: AssetComparisonPair,
  side: AssetComparisonSide,
  assets: readonly Asset[],
  loadAsset: (assetId: string) => Promise<Asset>,
): Promise<Asset> {
  const assetId = assetComparisonTarget(pair, side);
  const asset = assets.find((candidate) => candidate.id === assetId) ?? await loadAsset(assetId);
  if (asset.id !== assetId) {
    throw new Error('The comparison asset response did not match the requested asset.');
  }
  if (side === 'result' && asset.source_asset_id !== pair.inputAssetId) {
    throw new Error('The saved result does not match this comparison source.');
  }
  return asset;
}

export function cancelJobNotice(job: Job): string {
  if (job.state === 'cancelled') return 'Job stopped.';
  if (job.state === 'cancelling') return 'Stop requested. Waiting for the worker to exit.';
  if (job.state === 'queued') return 'This job is still queued. Try stopping it again.';
  if (job.state === 'running' || job.state === 'validating') {
    return 'This job could not be stopped at its current stage.';
  }
  return 'The job finished before cancellation took effect.';
}

export function isJobCancellable(job: Job | null): boolean {
  if (!job) return false;
  return job.state === 'queued' || job.state === 'running';
}

const meshFeatures: Record<MeshOperationId, string> = {
  'mesh.cleanup': 'cleanup',
  'mesh.voxel_remesh': 'voxel-remesh',
  'uv.unwrap': 'unwrap-uv',
  'render.optimize': 'optimize-rendering',
  'mesh.compress': 'compress',
  'texture.optimize': 'optimize-textures',
  'mesh.prepare': 'prepare',
  'mesh.retopology': 'retopology',
  'mesh.retopology_lato2': 'retopology-lato2',
  'mesh.repart': 'repart',
};

// A cloud task may stop after the primary save, before its export finishes.
export function savedJobAssetId(job: Job): string | undefined {
  if (isActiveJob(job)) return undefined;
  return job.result?.asset_id ?? (job.parameters?.provider ? job.parameters.cloud_asset_id : undefined);
}

export function canRecoverCloudJob(job: Job): boolean {
  return job.operation === 'model.generate' && Boolean(job.parameters?.provider && job.parameters.cloud_task_id)
    && !isActiveJob(job);
}

export function isJobRetryable(job: Job): boolean {
  if (job.state !== 'failed' && job.state !== 'cancelled') return false;
  if (job.parameters?.provider) return false;
  if (job.operation === 'runtime.models.install') return typeof job.parameters?.backend_id === 'string';
  if (job.operation === 'runtime.environment.setup' || job.operation === 'runtime.pixal3d.cuda_install_multiview'
    || job.operation === 'runtime.pixal3d.install_camera') return true;
  return Boolean(job.input_asset_id) && (job.operation === 'model.generate' || job.operation === 'mesh.simplify'
    || job.operation === 'mesh.repart_views' || job.operation === 'image.matte' || Object.hasOwn(meshFeatures, job.operation));
}

/** An error for the user, without the engine's name for its kind. */
export function engineProblem(cause: unknown, fallback: string): string {
  return cause instanceof Error ? cause.message.replace(/^(operation unavailable|conflict|invalid request):\s*/i, '') : fallback;
}

export function isGenerationOperation(operation: string): boolean {
  return operation === 'model.generate' || operation === 'image.generate';
}

export function generationLabel(inputMode?: 'text' | 'image'): string {
  return inputMode === 'text' ? 'Text-to-3D generation' : 'Image-to-3D generation';
}

export function isActiveJob(
  job: Job | null,
): job is Job & { state: 'queued' | 'running' | 'validating' | 'cancelling' } {
  return job !== null && ['queued', 'running', 'validating', 'cancelling'].includes(job.state);
}

export function canInspectJobHistoryRecord(
  trackedJob: Job | null,
  historyJob: Job,
): boolean {
  return !isActiveJob(trackedJob) || trackedJob.id === historyJob.id;
}

export function preferTrackedTerminalJob(trackedJob: Job | null, historyJob: Job): Job {
  return trackedJob?.id === historyJob.id && !isActiveJob(trackedJob)
    ? trackedJob
    : historyJob;
}

export function shouldDeferTrackedJobCompletion(trackedJob: Job | null, historyJob: Job): boolean {
  return isActiveJob(trackedJob)
    && trackedJob.id === historyJob.id
    && !isActiveJob(historyJob);
}

export class LatestRequestGuard {
  private sequence = 0;

  begin(): number {
    this.sequence += 1;
    return this.sequence;
  }

  isCurrent(requestId: number): boolean {
    return requestId === this.sequence;
  }

  invalidate(): void {
    this.sequence += 1;
  }
}

export function jobPollRetryDelay(failures: number): number {
  const failureCount = Number.isFinite(failures) ? Math.max(1, Math.floor(failures)) : 1;
  const exponent = Math.min(5, failureCount - 1);
  return Math.min(10_000, 500 * 2 ** exponent);
}

export class ApiResponseError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

/** The engine answered, and the requested record does not exist. */
export function isMissingResponse(cause: unknown): boolean {
  return cause instanceof ApiResponseError && cause.status === 404;
}

/** The engine requires a token and did not accept the one sent, if any. */
export function isUnauthorizedResponse(cause: unknown): boolean {
  return cause instanceof ApiResponseError && cause.status === 401;
}

/** The engine estimates the time from its answer on, which Studio shows for longer. */
function withExpectedEnd(job: Job): Job {
  return typeof job.remaining_ms === 'number' ? { ...job, expected_end: Date.now() + job.remaining_ms } : job;
}

interface EngineHealth {
  status: string;
  service: string;
  /** Older engines do not report this and never require a token. */
  auth_required?: boolean;
}

export class MeshHarborApi {
  private readonly generationKeys = new SubmissionKeys();
  private authRequired = false;
  /** Called when the engine refuses a request, and whether it carried a token. */
  onUnauthorized: ((hadToken: boolean) => void) | null = null;

  private send(path: string, init: RequestInit = {}, token: string | null = null): Promise<Response> {
    const headers = new Headers(init.headers);
    headers.set('X-MeshHarbor-Dashboard', 'local-ui-v1');
    if (token) headers.set('Authorization', `Bearer ${token}`);
    return fetch(path, { ...init, headers, mode: 'cors' });
  }

  // The token goes out only when the engine asks for one, so a token left over
  // from an earlier session changes nothing for an engine without that option.
  private async sendSignedIn(path: string, init?: RequestInit): Promise<Response> {
    const token = this.authRequired ? loadApiToken() : null;
    const response = await this.send(path, init, token);
    if (response.status === 401) {
      if (token) forgetApiToken(token);
      this.onUnauthorized?.(token !== null);
    }
    return response;
  }

  /** Tries a token on a real request and keeps it only if the engine accepts it. */
  async signIn(token: string): Promise<boolean> {
    const response = await this.send('/api/v1/jobs?limit=1', { cache: 'no-store', signal: AbortSignal.timeout(15_000) }, token);
    if (response.status === 401) return false;
    if (!response.ok) throw new ApiResponseError(`${response.status} ${response.statusText}`, response.status);
    saveApiToken(token);
    return true;
  }

  private async requestResponse(path: string, init: RequestInit = {}): Promise<Response> {
    const headers = new Headers(init.headers);
    if (init.body && !(init.body instanceof Blob) && typeof init.body === 'string') {
      headers.set('Content-Type', 'application/json');
    }
    const response = await this.sendSignedIn(path, { ...init, headers });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const payload = (await response.json()) as ApiErrorBody;
        if (payload.error) detail = payload.error;
      } catch {
        // Keep the useful HTTP status when the server did not return JSON.
      }
      throw new ApiResponseError(detail, response.status);
    }
    return response;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const response = await this.requestResponse(path, init);
    return (await response.json()) as T;
  }

  async health(signal?: AbortSignal): Promise<EngineHealth> {
    const response = await this.send('/api/v1/health', { signal });
    if (!response.ok) throw new Error(`MeshHarbor server returned ${response.status}.`);
    const health = (await response.json()) as EngineHealth;
    if (health.service !== 'meshharbor' || health.status !== 'ok') throw new Error('This does not look like a MeshHarbor server.');
    this.authRequired = health.auth_required === true;
    return health;
  }

  /** Whether the engine answers at all, regardless of what other endpoints do. */
  reachable(): Promise<boolean> {
    return this.health(AbortSignal.timeout(5_000)).then(() => true, () => false);
  }

  runtime(): Promise<RuntimeInfo> {
    return this.request('/api/v1/runtime', { signal: AbortSignal.timeout(15_000) });
  }

  connectCloud(provider: CloudModel['provider'], apiKey: string): Promise<CloudModel> {
    return this.request(`/api/v1/connections/cloud/${provider}`, {
      method: 'POST',
      body: JSON.stringify({ api_key: apiKey }),
    });
  }

  disconnectCloud(provider: CloudModel['provider']): Promise<CloudModel> {
    return this.request(`/api/v1/connections/cloud/${provider}`, { method: 'DELETE' });
  }

  blenderStatus(signal?: AbortSignal): Promise<{ connected: boolean }> {
    return this.request('/api/v1/blender', { signal, cache: 'no-store' });
  }

  installBlenderAddon(): Promise<{ version: string }> {
    return this.request('/api/v1/blender/install', { method: 'POST' });
  }

  downloadBlenderAddon(): Promise<Blob> {
    return this.requestBlob('/api/v1/blender/addon');
  }

  sendToBlender(assetId: string, signal: AbortSignal): Promise<BlenderTransfer> {
    return this.request('/api/v1/blender/send', {
      method: 'POST', body: JSON.stringify({ asset_id: assetId }), signal,
    });
  }

  blenderTransfer(transferId: string, signal: AbortSignal): Promise<BlenderTransfer> {
    return this.request(`/api/v1/blender/send/${encodeURIComponent(transferId)}`, { signal, cache: 'no-store' });
  }

  checkHuggingFaceConnection(backend: RuntimeBackendId, token?: string): Promise<HuggingFaceConnectionStatus> {
    const path = this.huggingFaceAccount(backend);
    return this.request(token === undefined ? `${path}/check` : path, {
      method: 'POST',
      ...(token !== undefined ? { body: JSON.stringify({ token }) } : {}),
      cache: 'no-store',
      redirect: 'error',
    });
  }

  checkModelAccess(backend: RuntimeBackendId, signal?: AbortSignal): Promise<HuggingFaceAccess> {
    return this.request(`${this.huggingFaceAccount(backend)}/model-access`, {
      method: 'POST', cache: 'no-store', redirect: 'error', signal,
    });
  }

  startHuggingFaceBrowserLogin(backend: RuntimeBackendId): Promise<HuggingFaceBrowserLogin> {
    return this.request(`${this.huggingFaceAccount(backend)}/sessions`, {
      method: 'POST', cache: 'no-store', redirect: 'error',
    });
  }

  huggingFaceBrowserLogin(backend: RuntimeBackendId, id: string, cancel = false): Promise<HuggingFaceBrowserLogin> {
    return this.request(`${this.huggingFaceAccount(backend)}/sessions/${encodeURIComponent(id)}`, {
      method: cancel ? 'DELETE' : 'GET', cache: 'no-store', redirect: 'error',
    });
  }

  private huggingFaceAccount(backend: RuntimeBackendId): string {
    return `/api/v1/connections/huggingface/${backend.endsWith('-cuda') ? 'cuda' : 'mlx'}`;
  }

  removeRuntimeFiles(backend: RuntimeBackendId, scope: 'huggingface' | 'model-files'): Promise<RuntimeInfo> {
    const path = scope === 'huggingface'
      ? this.huggingFaceAccount(backend) : `/api/v1/runtime/${backend}/model-files`;
    return this.request(path, {
      method: 'DELETE',
      body: JSON.stringify({ confirmed: true }),
      cache: 'no-store',
      redirect: 'error',
    });
  }

  installCatalogModel(backend: RuntimeBackendId, gated: boolean, modelPackage: OptionalPackage | 'base' = 'base'): Promise<Job> {
    return this.request(`/api/v1/runtime/${backend}/install`, {
      method: 'POST',
      body: JSON.stringify({ confirmed: true, confirm_gated_access: gated, package: modelPackage }),
    });
  }

  setupModelEnvironment(): Promise<Job> {
    return this.request('/api/v1/runtime/environment/setup', {
      method: 'POST',
      body: JSON.stringify({ confirmed: true }),
    });
  }

  runtimeJobs(backend: RuntimeBackendId, signal: AbortSignal): Promise<Job[]> {
    return this.request(`/api/v1/runtime/${backend}/jobs`, { signal });
  }

  operations(): Promise<Operation[]> {
    return this.request('/api/v1/operations', { signal: AbortSignal.timeout(15_000) });
  }

  assetPage(limit = 50, cursor: string | null = null, filters: AssetPageFilters = {}): Promise<AssetPage> {
    const boundedLimit = Number.isFinite(limit) ? Math.min(100, Math.max(1, Math.trunc(limit))) : 50;
    const params = new URLSearchParams({ limit: String(boundedLimit) });
    if (cursor) params.set('cursor', cursor);
    const query = filters.query?.trim();
    if (query) params.set('q', query);
    if (filters.kind && !filters.modelsOnly) params.set('kind', filters.kind);
    if (filters.derived !== undefined) params.set(filters.modelsOnly ? 'generated' : 'derived', String(filters.derived));
    return this.request(`/api/v1/${filters.modelsOnly ? 'models' : 'assets'}?${params.toString()}`);
  }

  modelVersions(modelId: string, before?: number, signal?: AbortSignal): Promise<ModelVersionPage> {
    const params = new URLSearchParams({ limit: '20' });
    if (before !== undefined) params.set('before', String(before));
    return this.request(`/api/v1/models/${encodeURIComponent(modelId)}/versions?${params}`, { signal });
  }

  restoreModelVersion(modelId: string, assetId: string): Promise<Asset> {
    return this.request(`/api/v1/models/${encodeURIComponent(modelId)}/current`, {
      method: 'PUT',
      body: JSON.stringify({ asset_id: assetId }),
    });
  }

  /** An open response that tells when jobs may have changed. */
  async events(signal: AbortSignal): Promise<ReadableStream<Uint8Array>> {
    const response = await this.requestResponse('/api/v1/events', { signal, cache: 'no-store' });
    if (!response.body) throw new Error('This browser cannot read engine events.');
    return response.body;
  }

  async jobs(limit = 20, options: { includeActive?: boolean; before?: string } = {}): Promise<Job[]> {
    const boundedLimit = Number.isFinite(limit) ? Math.min(100, Math.max(1, Math.trunc(limit))) : 20;
    const params = new URLSearchParams({ limit: String(boundedLimit) });
    if (options.includeActive) params.set('include_active', 'true');
    if (options.before) params.set('before', options.before);
    return (await this.request<Job[]>(`/api/v1/jobs?${params}`, { signal: AbortSignal.timeout(15_000) })).map(withExpectedEnd);
  }

  /** The engine converts formats other than GLB, going by the file's extension. */
  importModel(file: File): Promise<Asset> {
    const filename = encodeURIComponent(file.name);
    return this.request(`/api/v1/assets?filename=${filename}`, {
      method: 'POST',
      headers: { 'Content-Type': /\.glb$/i.test(file.name) ? 'model/gltf-binary' : 'application/octet-stream' },
      body: file,
    });
  }

  importImage(file: File): Promise<Asset> {
    const filename = encodeURIComponent(file.name);
    return this.request(`/api/v1/assets?filename=${filename}`, {
      method: 'POST',
      headers: { 'Content-Type': file.type || 'application/octet-stream' },
      body: file,
    });
  }

  artifact(asset: Asset, signal?: AbortSignal): Promise<Blob> {
    // Editable exports are not substitutes for the stored preview artifact.
    const candidates = asset.artifacts.filter((entry) => !['quad_topology', 'quad_obj', 'cloud_export'].includes(entry.kind)
      && !entry.kind.startsWith('lod_'));
    const artifact = candidates.find((entry) => entry.mime_type === asset.mime_type)
      ?? candidates.find((entry) => entry.kind === 'source') ?? candidates[0];
    if (!artifact) throw new Error('This asset has no downloadable artifact.');
    return this.downloadArtifact(artifact, signal);
  }

  downloadArtifact(artifact: Artifact, signal?: AbortSignal): Promise<Blob> {
    return this.downloadArtifactById(artifact.id, signal);
  }

  downloadArtifactById(id: string, signal?: AbortSignal): Promise<Blob> {
    return this.requestBlob(`/api/v1/artifacts/${encodeURIComponent(id)}`, signal);
  }

  async exportModel(assetId: string, format: ModelFormat): Promise<{ blob: Blob; filename: string }> {
    const response = await this.requestResponse(`/api/v1/assets/${encodeURIComponent(assetId)}/exports`, {
      method: 'POST',
      body: JSON.stringify({ format }),
    });
    const encoded = response.headers.get('Content-Disposition')?.match(/(?:^|;\s*)filename\*=UTF-8''([^;]+)/i)?.[1];
    const blob = await response.blob();
    return { blob, filename: encoded ? decodeURIComponent(encoded) : `model.${blob.type === 'application/zip' ? 'zip' : format}` };
  }

  private async requestBlob(path: string, signal?: AbortSignal): Promise<Blob> {
    const response = await this.sendSignedIn(path, { signal });
    if (!response.ok) throw new Error(`Artifact download failed (${response.status}).`);
    return response.blob();
  }

  createSimplifyJob(assetId: string, targetTriangles: number, maxError: number): Promise<Job> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/simplify`, {
      method: 'POST',
      body: JSON.stringify({ target_triangles: targetTriangles, max_error: maxError }),
    });
  }

  preflightRetopology(assetId: string, targetQuads?: number, signal?: AbortSignal): Promise<RetopologyPreflight> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/retopology-preflight`, {
      method: 'POST',
      body: JSON.stringify({ target_quads: targetQuads }),
      signal,
    });
  }

  createMeshOperationJob(
    assetId: string,
    operation: MeshOperationId,
    parameters: MeshParameters = {},
  ): Promise<Job> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/${meshFeatures[operation]}`, {
      method: 'POST',
      body: JSON.stringify(parameters),
    });
  }

  repartViews(assetId: string, signal?: AbortSignal): Promise<RepartViews> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/repart-views`, { signal });
  }

  async repartView(assetId: string, view: number, signal?: AbortSignal): Promise<Blob> {
    const response = await this.requestResponse(`/api/v1/assets/${encodeURIComponent(assetId)}/repart-views/${view}`, { signal });
    return response.blob();
  }

  /** The pixels of one view that a selection covers: white, and transparent elsewhere. */
  async previewRepart(assetId: string, parameters: RepartParameters, signal?: AbortSignal): Promise<Blob> {
    const response = await this.requestResponse(`/api/v1/assets/${encodeURIComponent(assetId)}/repart/preview`, {
      method: 'POST',
      body: JSON.stringify(parameters),
      signal,
    });
    return response.blob();
  }

  createRepartViewsJob(assetId: string): Promise<Job> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/repart-views`, { method: 'POST' });
  }

  /** Cuts the object out of an image. The job makes a new image. */
  createMatteJob(assetId: string): Promise<Job> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/matte`, { method: 'POST', body: '{}' });
  }

  /** How far the surface of a model is from that of another version. */
  compareMeshes(assetId: string, referenceAssetId: string, signal?: AbortSignal): Promise<MeshComparison> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/compare`, {
      method: 'POST',
      body: JSON.stringify({ reference_asset_id: referenceAssetId }),
      signal,
    });
  }

  /** Starts one job, or with a count one for each of that many seeds. */
  async createModelGenerationJobs(input: GenerationInput, backendId: string, parameters: GenerationParameters, count = 1): Promise<Job[]> {
    const body = JSON.stringify({
      input,
      parameters: { ...parameters, backend_id: backendId },
      ...(count > 1 ? { count } : {}),
    });
    try {
      const jobs = await this.request<Job | Job[]>(count > 1 ? '/api/v1/generation/variants' : '/api/v1/generation', {
        method: 'POST',
        headers: { 'Idempotency-Key': this.generationKeys.keyFor(body) },
        body,
      });
      this.generationKeys.accepted(body);
      return Array.isArray(jobs) ? jobs : [jobs];
    } catch (cause) {
      if (cause instanceof ApiResponseError) this.generationKeys.refused(body);
      throw cause;
    }
  }

  async job(jobId: string): Promise<Job> {
    return withExpectedEnd(await this.request<Job>(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { signal: AbortSignal.timeout(15_000) }));
  }

  jobSteps(jobId: string, signal?: AbortSignal): Promise<JobStep[]> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/steps`, { signal, cache: 'no-store' });
  }

  generationQueue(signal?: AbortSignal): Promise<string[]> {
    return this.request('/api/v1/generation/queue', { signal, cache: 'no-store' });
  }

  swapGenerationQueue(jobId: string, swapWith: string): Promise<string[]> {
    return this.request('/api/v1/generation/queue', {
      method: 'POST',
      body: JSON.stringify({ job_id: jobId, swap_with: swapWith }),
    });
  }

  async cancelJob(jobId: string, queuedOnly = false): Promise<Job> {
    try {
      return await this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel${queuedOnly ? '?queued_only=true' : ''}`, { method: 'POST' });
    } catch (cancelError) {
      // The worker may claim the queued job before the cancellation reaches the store.
      // Refresh once so Studio can show the authoritative state rather than stale "queued" data.
      try {
        const current = await this.job(jobId);
        if (current.state !== 'queued') return current;
      } catch {
        // Keep the original cancellation error if the status refresh also fails.
      }
      throw cancelError;
    }
  }

  recoverCloudJob(jobId: string): Promise<Job> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/recover-cloud`, { method: 'POST' });
  }

  retryJob(jobId: string, confirmDownload: boolean): Promise<Job> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}/retry`, {
      method: 'POST', body: JSON.stringify({ confirm_download: confirmDownload }),
    });
  }

  library(cursor?: string, signal?: AbortSignal): Promise<LibraryStatus> {
    const query = cursor ? `?cursor=${encodeURIComponent(cursor)}` : '';
    return this.request(`/api/v1/library${query}`, { signal });
  }

  organize(assetId: string, change: LibraryAction): Promise<Asset> {
    return this.request(`/api/v1/library/${encodeURIComponent(assetId)}`, {
      method: 'PUT', body: JSON.stringify(change),
    });
  }

  /** Permanently deletes what is in Trash, unless it changed since `trashCount` was shown. */
  emptyTrash(trashCount: number): Promise<{ removed_files: number }> {
    return this.request('/api/v1/library/empty-trash', {
      method: 'POST', body: JSON.stringify({ confirmed: true, trash_count: trashCount }),
    });
  }

  derivedAsset(assetId: string, signal?: AbortSignal): Promise<Asset> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}`, { signal });
  }

  // A saved result is independent of the job that produced it. Only retry
  // transient reads, never a submission or a permanent error such as 404.
  async jobResultAsset(assetId: string, signal?: AbortSignal): Promise<Asset> {
    for (let attempt = 0; ; attempt++) {
      signal?.throwIfAborted();
      const timeout = AbortSignal.timeout(10_000);
      try {
        const asset = await this.derivedAsset(assetId, signal ? AbortSignal.any([signal, timeout]) : timeout);
        if (asset.id !== assetId) throw new Error('The saved result did not match the requested asset.');
        return asset;
      } catch (cause) {
        const transient = cause instanceof ApiResponseError
          ? cause.status >= 500 || cause.status === 408 || cause.status === 429
          : cause instanceof TypeError || timeout.aborted;
        if (signal?.aborted || !transient || attempt >= 2) throw cause;
        await new Promise(resolve => setTimeout(resolve, jobPollRetryDelay(attempt + 1)));
      }
    }
  }
}

