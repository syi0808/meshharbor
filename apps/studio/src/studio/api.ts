import type { ApiErrorBody, Artifact, Asset, AssetKind, AssetPage, CloudModel, GenerationInput, GenerationParameters, HuggingFaceAccess, HuggingFaceBrowserLogin, HuggingFaceConnectionStatus, Job, JobStep, LibraryAction, LibraryStatus, MeshOperationId, ModelFormat, ModelVersionPage, Operation, RetopologyPreflight, RuntimeBackendId, RuntimeInfo } from './types';
import { forgetApiToken, loadApiToken, saveApiToken } from './api-token.ts';
import { SubmissionKeys } from './submission-keys.ts';

export const MAX_ASSET_IMPORT_FILES = 10;
export const MAX_IMAGE_IMPORT_BYTES = 16 * 1024 * 1024;
export const MAX_GLB_IMPORT_BYTES = 512 * 1024 * 1024;

export interface BlenderTransfer {
  id: string;
  stage: 'waiting' | 'importing' | 'succeeded' | 'failed';
  error: string | null;
}

export type AssetImportKind = 'mesh' | 'image';

export interface AssetImportFailure {
  index: number;
  fileName: string;
  message: string;
}

export interface AssetImportProgress {
  current: number;
  total: number;
  fileName: string;
}

export interface AssetImportBatchResult<TAsset> {
  assets: TAsset[];
  failures: AssetImportFailure[];
  skippedCount: number;
  attemptedCount: number;
}

export interface AssetImportUiSnapshot {
  selectedId: string | null;
  filters: { query: string; kind: string; origin: string };
  searchInput: string;
  browserInteractionRevision: number;
  selectionInteractionRevision: number;
}

/** Keep user changes made while sequential uploads are in flight. */
export function planAssetImportUiCompletion(
  started: AssetImportUiSnapshot,
  current: AssetImportUiSnapshot,
): { resetFilters: boolean; selectFirstImportedAsset: boolean } {
  const sameFilters = started.filters.query === current.filters.query
    && started.filters.kind === current.filters.kind
    && started.filters.origin === current.filters.origin;
  return {
    resetFilters: sameFilters
      && started.searchInput === current.searchInput
      && started.browserInteractionRevision === current.browserInteractionRevision,
    selectFirstImportedAsset: started.selectedId === current.selectedId
      && started.selectionInteractionRevision === current.selectionInteractionRevision,
  };
}

/**
 * Upload a bounded selection in order. Invalid files are reported without a request;
 * each valid file is attempted once, and one failure never prevents later files.
 */
export async function importAssetBatch<TFile extends { name: string; size: number }, TAsset>(
  files: ArrayLike<TFile>,
  upload: (file: TFile, kind: AssetImportKind) => Promise<TAsset>,
  onProgress?: (progress: AssetImportProgress) => void,
): Promise<AssetImportBatchResult<TAsset>> {
  const totalFiles = Number.isFinite(files.length) ? Math.max(0, Math.floor(files.length)) : 0;
  const boundedCount = Math.min(totalFiles, MAX_ASSET_IMPORT_FILES);
  const candidates: Array<{ file: TFile; kind: AssetImportKind; index: number }> = [];
  const failures: AssetImportFailure[] = [];

  for (let index = 0; index < boundedCount; index += 1) {
    const file = files[index];
    if (!file) continue;
    const name = file.name.toLowerCase();
    const kind: AssetImportKind | null = name.endsWith('.glb')
      ? 'mesh'
      : /\.(png|jpe?g)$/.test(name) ? 'image' : null;
    if (!kind) {
      failures.push({ index, fileName: file.name, message: 'Unsupported file type. Choose a .glb, .png, .jpg, or .jpeg file.' });
      continue;
    }
    if (!Number.isFinite(file.size) || file.size < 0) {
      failures.push({ index, fileName: file.name, message: 'Could not determine the file size.' });
      continue;
    }
    if (file.size === 0) {
      failures.push({ index, fileName: file.name, message: 'The file is empty.' });
      continue;
    }
    const sizeLimit = kind === 'image' ? MAX_IMAGE_IMPORT_BYTES : MAX_GLB_IMPORT_BYTES;
    if (file.size > sizeLimit) {
      const sizeLimitMiB = sizeLimit / (1024 * 1024);
      failures.push({
        index,
        fileName: file.name,
        message: `File exceeds the ${sizeLimitMiB} MiB ${kind === 'image' ? 'image' : 'GLB'} limit.`,
      });
      continue;
    }
    candidates.push({ file, kind, index });
  }

  const assets: TAsset[] = [];
  let attemptedCount = 0;
  for (const candidate of candidates) {
    attemptedCount += 1;
    onProgress?.({
      current: attemptedCount,
      total: candidates.length,
      fileName: candidate.file.name,
    });
    try {
      assets.push(await upload(candidate.file, candidate.kind));
    } catch (cause) {
      const message = cause instanceof Error ? cause.message.trim() : '';
      failures.push({
        index: candidate.index,
        fileName: candidate.file.name,
        message: message || 'Upload failed.',
      });
    }
  }

  failures.sort((left, right) => left.index - right.index);
  return {
    assets,
    failures,
    skippedCount: Math.max(0, totalFiles - boundedCount),
    attemptedCount,
  };
}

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
  'mesh.retopology': 'retopology',
  'mesh.retopology_lato2': 'retopology-lato2',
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
  if (job.operation === 'runtime.environment.setup' || job.operation === 'runtime.pixal3d.cuda_install_multiview') return true;
  return Boolean(job.input_asset_id) && (job.operation === 'model.generate' || job.operation === 'mesh.simplify'
    || Object.hasOwn(meshFeatures, job.operation));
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

export type JobReportListState = 'available' | 'empty' | 'partial' | 'unavailable';

export interface JobReportMetric {
  label: string;
  value: string;
}

export interface JobReportList {
  label: string;
  state: JobReportListState;
  values: string[];
  omittedCount: number;
}

export interface JobReportCardModel {
  title: string;
  jobId: string;
  inputAssetId: string | null;
  resultAssetId: string | null;
  reportAvailable: boolean;
  metrics: JobReportMetric[];
  lists: JobReportList[];
  warnings: string[];
  warningsState: 'available' | 'empty' | 'unavailable';
  warningsMessage: string;
  warningFormatIssue: boolean;
}

type JobReportFormatter = 'count' | 'bytes' | 'milliseconds' | 'decimal' | 'percent' | 'text' | 'boolean' | 'quad-target';

interface JobReportField {
  key: string;
  label: string;
  formatter: JobReportFormatter;
}

interface JobReportListField {
  key: string;
  label: string;
  formatter: 'text-list' | 'count-list';
}

interface JobReportSchema {
  title: string;
  metrics: JobReportField[];
  lists?: JobReportListField[];
}

const MAX_REPORT_LIST_ITEMS = 256;

const JOB_REPORT_SCHEMAS: Record<string, JobReportSchema> = {
  'model.generate': {
    title: '3D generation',
    metrics: [
      { key: 'backend_id', label: 'Backend', formatter: 'text' },
      { key: 'seed', label: 'Seed', formatter: 'count' },
      { key: 'resolution', label: 'Resolution', formatter: 'count' },
      { key: 'texture_size', label: 'Texture size', formatter: 'count' },
      { key: 'target_faces', label: 'Target faces', formatter: 'count' },
      { key: 'elapsed_ms', label: 'Elapsed time', formatter: 'milliseconds' },
    ],
  },
  'mesh.simplify': {
    title: 'Simplification',
    metrics: [
      { key: 'triangles_before', label: 'Triangles before', formatter: 'count' },
      { key: 'triangles_after', label: 'Triangles after', formatter: 'count' },
      { key: 'target_triangles', label: 'Triangle limit', formatter: 'count' },
      { key: 'geometric_error', label: 'Geometric error', formatter: 'decimal' },
      { key: 'optimized_primitives', label: 'Optimized primitives', formatter: 'count' },
    ],
    lists: [{ key: 'preserved', label: 'Preserved data', formatter: 'text-list' }],
  },
  'mesh.cleanup': {
    title: 'Mesh cleanup',
    metrics: [
      { key: 'triangles_before', label: 'Triangles before', formatter: 'count' },
      { key: 'triangles_after', label: 'Triangles after', formatter: 'count' },
      { key: 'repeated_index_triangles_removed', label: 'Repeated-index triangles removed', formatter: 'count' },
      { key: 'zero_area_triangles_removed', label: 'Zero-area triangles removed', formatter: 'count' },
      { key: 'duplicate_triangles_removed', label: 'Duplicate triangles removed', formatter: 'count' },
      { key: 'simplified_triangles_removed', label: 'Triangles removed by simplification', formatter: 'count' },
      { key: 'modified_primitives', label: 'Modified primitives', formatter: 'count' },
    ],
    lists: [{ key: 'preserved', label: 'Preserved data', formatter: 'text-list' }],
  },
  'mesh.voxel_remesh': {
    title: 'Voxel Remesh',
    metrics: [
      { key: 'resolution', label: 'Voxel resolution', formatter: 'count' },
      { key: 'input_triangles', label: 'Input triangles', formatter: 'count' },
      { key: 'output_triangles', label: 'Output triangles', formatter: 'count' },
      { key: 'output_vertices', label: 'Output vertices', formatter: 'count' },
    ],
  },
  'render.optimize': {
    title: 'Render optimization',
    metrics: [
      { key: 'triangles', label: 'Triangles', formatter: 'count' },
      { key: 'processed_primitives', label: 'Processed primitives', formatter: 'count' },
      { key: 'reordered_primitives', label: 'Reordered primitives', formatter: 'count' },
      { key: 'skipped_translucent_primitives', label: 'Translucent primitives skipped', formatter: 'count' },
      { key: 'vertex_cache_size', label: 'Vertex cache size', formatter: 'count' },
      { key: 'vertex_cache_misses_before', label: 'Cache misses before', formatter: 'count' },
      { key: 'vertex_cache_misses_after', label: 'Cache misses after', formatter: 'count' },
      { key: 'overdraw_threshold', label: 'Overdraw threshold', formatter: 'decimal' },
    ],
    lists: [{ key: 'preserved', label: 'Preserved data', formatter: 'text-list' }],
  },
  'mesh.compress': {
    title: 'Mesh compression',
    metrics: [
      { key: 'input_bytes', label: 'Input size', formatter: 'bytes' },
      { key: 'output_bytes', label: 'Output size', formatter: 'bytes' },
      { key: 'bytes_saved', label: 'Bytes saved', formatter: 'bytes' },
      { key: 'compressed_buffer_views', label: 'Compressed buffer views', formatter: 'count' },
      { key: 'uncompressed_buffer_views', label: 'Uncompressed buffer views', formatter: 'count' },
      { key: 'extension', label: 'Required extension', formatter: 'text' },
      { key: 'extension_required', label: 'Extension required', formatter: 'boolean' },
    ],
  },
  'mesh.separate_parts': {
    title: 'Connected parts',
    metrics: [
      { key: 'triangles_before', label: 'Triangles before', formatter: 'count' },
      { key: 'connected_parts', label: 'Connected parts', formatter: 'count' },
      { key: 'output_primitives', label: 'Output primitives', formatter: 'count' },
      { key: 'grouped_components', label: 'Grouped components', formatter: 'count' },
      { key: 'method', label: 'Method', formatter: 'text' },
    ],
    lists: [{ key: 'triangles_per_part', label: 'Triangles per output primitive', formatter: 'count-list' }],
  },
  'uv.unwrap': {
    title: 'UV unwrap',
    metrics: [
      { key: 'source_triangles', label: 'Source triangles', formatter: 'count' },
      { key: 'output_triangles', label: 'Output triangles', formatter: 'count' },
      { key: 'zero_area_triangles_removed', label: 'Zero-area triangles omitted', formatter: 'count' },
      { key: 'source_vertices', label: 'Source vertices', formatter: 'count' },
      { key: 'output_vertices', label: 'Output vertices', formatter: 'count' },
      { key: 'atlas_width', label: 'Atlas width', formatter: 'count' },
      { key: 'atlas_height', label: 'Atlas height', formatter: 'count' },
      { key: 'chart_count', label: 'Charts', formatter: 'count' },
      { key: 'covered_texels', label: 'Covered texels', formatter: 'count' },
      { key: 'gutter_texels', label: 'Gutter texels', formatter: 'count' },
    ],
    lists: [
      { key: 'preserved_attributes', label: 'Preserved attributes', formatter: 'text-list' },
      { key: 'rebaked_maps', label: 'Rebaked maps', formatter: 'text-list' },
    ],
  },
  'mesh.retopology': {
    title: 'Quad retopology',
    metrics: [
      { key: 'input_vertices', label: 'Input vertices', formatter: 'count' },
      { key: 'input_triangles', label: 'Input triangles', formatter: 'count' },
      { key: 'requested_quads', label: 'Requested quads', formatter: 'quad-target' },
      { key: 'output_vertices', label: 'Output vertices', formatter: 'count' },
      { key: 'output_quads', label: 'Output quads', formatter: 'count' },
      { key: 'preview_triangles', label: 'Preview triangles', formatter: 'count' },
      { key: 'algorithm', label: 'Algorithm', formatter: 'text' },
    ],
  },
  'mesh.retopology_lato2': {
    title: 'Mesh to Mesh · LATO.2',
    metrics: [
      { key: 'backend_id', label: 'Backend', formatter: 'text' },
      { key: 'input_triangles', label: 'Input triangles', formatter: 'count' },
      { key: 'target_triangles', label: 'Target triangles', formatter: 'count' },
      { key: 'output_triangles', label: 'Output triangles', formatter: 'count' },
      { key: 'retopology_vertices', label: 'Geometry vertices', formatter: 'count' },
      { key: 'projection_coverage', label: 'Texture projection coverage', formatter: 'percent' },
      { key: 'unfilled_texels', label: 'Unfilled texels', formatter: 'count' },
    ],
    lists: [{ key: 'rebaked_maps', label: 'Rebaked maps', formatter: 'text-list' }],
  },
};

function reportObject(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function formatReportField(value: unknown, formatter: JobReportFormatter): string {
  if (formatter === 'quad-target' && value === null) return 'Automatic';
  if (formatter === 'text') {
    return typeof value === 'string' && value.trim() ? value : 'Not reported';
  }
  if (formatter === 'boolean') {
    return typeof value === 'boolean' ? (value ? 'Required' : 'Not required') : 'Not reported';
  }
  if (formatter === 'decimal') {
    return typeof value === 'number'
      && Number.isFinite(value)
      && value >= 0
      && value <= Number.MAX_SAFE_INTEGER
      ? value.toLocaleString(undefined, { maximumSignificantDigits: 6 })
      : 'Not reported';
  }
  if (formatter === 'percent') {
    return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
      ? `${(value * 100).toFixed(1)}%`
      : 'Not reported';
  }
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) return 'Not reported';
  const formatted = value.toLocaleString();
  if (formatter === 'bytes') return `${formatted} B`;
  return formatter === 'milliseconds' ? `${formatted} ms` : formatted;
}

function reportList(
  object: Record<string, unknown> | null,
  field: JobReportListField,
  labelPrefix = '',
): JobReportList {
  const raw = object?.[field.key];
  if (!Array.isArray(raw)) {
    return { label: `${labelPrefix}${field.label}`, state: 'unavailable', values: [], omittedCount: 0 };
  }
  if (raw.length === 0) {
    return { label: `${labelPrefix}${field.label}`, state: 'empty', values: [], omittedCount: 0 };
  }

  let invalidEntry = false;
  const displayed = raw.slice(0, MAX_REPORT_LIST_ITEMS);
  const omittedCount = raw.length - displayed.length;
  const values = displayed.map((entry, index) => {
    if (field.formatter === 'count-list') {
      const value = formatReportField(entry, 'count');
      if (value === 'Not reported') invalidEntry = true;
      return `Part ${index + 1}: ${value}`;
    }
    if (typeof entry !== 'string' || !entry.trim()) {
      invalidEntry = true;
      return null;
    }
    return entry;
  }).filter((entry): entry is string => entry !== null);

  return {
    label: `${labelPrefix}${field.label}`,
    state: invalidEntry || omittedCount > 0 ? 'partial' : 'available',
    values,
    omittedCount,
  };
}

interface ReportWarnings {
  available: boolean;
  formatIssue: boolean;
  values: string[];
}

function readReportWarnings(object: Record<string, unknown> | null, prefix = ''): ReportWarnings {
  const raw = object?.warnings;
  if (!Array.isArray(raw)) return { available: false, formatIssue: false, values: [] };
  let formatIssue = false;
  const values: string[] = [];
  for (const entry of raw) {
    if (typeof entry !== 'string') {
      formatIssue = true;
      continue;
    }
    values.push(`${prefix}${entry}`);
  }
  return { available: true, formatIssue, values };
}

/** Turn known operation reports into a curated, text-only card model. */
export function jobResultCardModel(job: Job | null | undefined): JobReportCardModel | null {
  if (!job || job.state !== 'succeeded') return null;
  const generation = isGenerationOperation(job.operation);
  const schema = JOB_REPORT_SCHEMAS[generation ? 'model.generate' : job.operation];
  if (!schema) return null;

  const resultObject = reportObject(job.result);
  const report = generation ? resultObject : reportObject(resultObject?.report);
  const metricFields = generation && (report?.backend_id === 'lato2-cuda' || report?.backend_id === 'lato2-mlx')
    ? schema.metrics.filter(field => !['resolution', 'texture_size', 'target_faces'].includes(field.key))
      .concat([{ key: 'target_vertices', label: 'Target vertices', formatter: 'count' }])
    : schema.metrics;
  const metrics = metricFields.map((field) => ({
    label: field.label,
    value: formatReportField(report?.[field.key], field.formatter),
  }));
  const lists = (schema.lists ?? []).map((field) => reportList(report, field));
  let warnings = readReportWarnings(report);
  let warningsState: JobReportCardModel['warningsState'] = warnings.available ? 'empty' : 'unavailable';
  if (warnings.values.length > 0) warningsState = 'available';
  let warningFormatIssue = warnings.formatIssue;
  const warningValues = [...warnings.values];

  if (job.operation === 'mesh.retopology') {
    const projection = reportObject(report?.appearance_projection);
    if (projection) {
      const projectedMetrics: JobReportField[] = [
        { key: 'source_triangles', label: 'Source triangles', formatter: 'count' },
        { key: 'target_triangles', label: 'Target triangles', formatter: 'count' },
        { key: 'output_triangles', label: 'Output triangles', formatter: 'count' },
        { key: 'output_vertices', label: 'Output vertices', formatter: 'count' },
        { key: 'atlas_width', label: 'Atlas width', formatter: 'count' },
        { key: 'atlas_height', label: 'Atlas height', formatter: 'count' },
        { key: 'chart_count', label: 'Charts', formatter: 'count' },
        { key: 'covered_texels', label: 'Covered texels', formatter: 'count' },
        { key: 'gutter_texels', label: 'Gutter texels', formatter: 'count' },
        { key: 'projection_attempted_texels', label: 'Projection texels attempted', formatter: 'count' },
        { key: 'projection_covered_texels', label: 'Projection texels covered', formatter: 'count' },
        { key: 'projection_coverage', label: 'Projection coverage', formatter: 'percent' },
        { key: 'ambiguous_texels', label: 'Ambiguous texels', formatter: 'count' },
        { key: 'maximum_projection_distance', label: 'Maximum projection distance', formatter: 'decimal' },
        { key: 'projection_distance_limit', label: 'Projection distance limit', formatter: 'decimal' },
      ];
      metrics.push(...projectedMetrics.map((field) => ({
        label: `Appearance · ${field.label}`,
        value: formatReportField(projection[field.key], field.formatter),
      })));
      lists.push(reportList(projection, { key: 'rebaked_maps', label: 'Rebaked maps', formatter: 'text-list' }, 'Appearance · '));

      const projectionWarnings = readReportWarnings(projection, 'Appearance projection: ');
      warningFormatIssue ||= !projectionWarnings.available || projectionWarnings.formatIssue;
      if (projectionWarnings.values.length > 0) {
        warningValues.push(...projectionWarnings.values);
        warningsState = 'available';
      }
    }
  }
  if (warningFormatIssue && warningValues.length === 0) warningsState = 'unavailable';

  return {
    title: generation ? generationLabel(job.parameters?.input_mode) : schema.title,
    jobId: typeof job.id === 'string' && job.id ? job.id : 'Not reported',
    inputAssetId: typeof job.input_asset_id === 'string' && job.input_asset_id ? job.input_asset_id : null,
    resultAssetId: typeof job.result?.asset_id === 'string' && job.result.asset_id ? job.result.asset_id : null,
    reportAvailable: report !== null,
    metrics,
    lists,
    warnings: warningValues,
    warningsState,
    warningsMessage: job.operation === 'image.generate'
      ? 'Image generation does not include a warning list in its saved result.'
      : generation
        ? 'Generation does not include a warning list in its saved result.'
      : warningFormatIssue
        ? 'Warning details are missing or malformed in this saved result.'
        : 'Warning list unavailable in this report.',
    warningFormatIssue,
  };
}

export function jobReportMatchesAsset(job: Job | null, assetId: string | null): boolean {
  return job?.state === 'succeeded'
    && typeof assetId === 'string'
    && assetId.length > 0
    && (assetId === job.input_asset_id || assetId === job.result?.asset_id);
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

  installCatalogModel(backend: RuntimeBackendId, gated: boolean, modelPackage: 'base' | 'multiview' = 'base'): Promise<Job> {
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

  installQuadriflowBackend(): Promise<{ release_tag: string; executable: string; already_installed: boolean }> {
    return this.request('/api/v1/runtime/quadriflow/install', { method: 'POST' });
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

  jobs(limit = 20, options: { includeActive?: boolean; before?: string } = {}): Promise<Job[]> {
    const boundedLimit = Number.isFinite(limit) ? Math.min(100, Math.max(1, Math.trunc(limit))) : 20;
    const params = new URLSearchParams({ limit: String(boundedLimit) });
    if (options.includeActive) params.set('include_active', 'true');
    if (options.before) params.set('before', options.before);
    return this.request(`/api/v1/jobs?${params}`, { signal: AbortSignal.timeout(15_000) });
  }

  importGlb(file: File): Promise<Asset> {
    const filename = encodeURIComponent(file.name);
    return this.request(`/api/v1/assets?filename=${filename}`, {
      method: 'POST',
      headers: { 'Content-Type': 'model/gltf-binary' },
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
    const candidates = asset.artifacts.filter((entry) => !['quad_topology', 'quad_obj', 'cloud_export'].includes(entry.kind));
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
    parameters: Record<string, number | boolean | string> = {},
  ): Promise<Job> {
    return this.request(`/api/v1/assets/${encodeURIComponent(assetId)}/${meshFeatures[operation]}`, {
      method: 'POST',
      body: JSON.stringify(parameters),
    });
  }

  async createModelGenerationJob(input: GenerationInput, backendId: string, parameters: GenerationParameters): Promise<Job> {
    const body = JSON.stringify({
      input,
      parameters: { ...parameters, backend_id: backendId },
    });
    try {
      const job = await this.request<Job>('/api/v1/generation', {
        method: 'POST',
        headers: { 'Idempotency-Key': this.generationKeys.keyFor(body) },
        body,
      });
      this.generationKeys.accepted(body);
      return job;
    } catch (cause) {
      if (cause instanceof ApiResponseError) this.generationKeys.refused(body);
      throw cause;
    }
  }

  job(jobId: string): Promise<Job> {
    return this.request(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { signal: AbortSignal.timeout(15_000) });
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

