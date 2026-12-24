// The records of the engine's API. `api-schema.ts` is generated from its OpenAPI
// document. Only the parts that the document leaves open are described here.
import type { components } from './api-schema';

type Schema = components['schemas'];
type Narrow<Record, Known> = Omit<Record, keyof Known> & Known;

export type AssetKind = Schema['AssetKind'];
export type Artifact = Schema['Artifact'];
export type Asset = Narrow<Schema['Asset'], { metadata: Record<string, unknown> }>;
export type AssetPage = Narrow<Schema['AssetPage'], { items: Asset[] }>;
export type ModelVersion = Schema['ModelVersion'];
export type ModelVersionPage = Schema['ModelVersionPage'];
export type LibraryAction = Schema['LibraryAction'];
export type LibraryStatus = Narrow<Schema['LibraryStatus'], {
  trash: Array<Narrow<Schema['TrashEntry'], { kind: AssetKind }>>;
}>;
export type ModelFormat = Schema['ModelFormat'];
export type MeshComparison = Schema['MeshComparison'];
export type Operation = Schema['OperationDescriptor'];
export type RetopologyPreflight = Schema['QuadRetopologyPreflight'];
export type BlenderTransfer = Schema['SendStatus'];
export type ApiErrorBody = Partial<Schema['ApiErrorBody']>;

export type MeshOperationId = 'mesh.retopology' | 'mesh.retopology_lato2' | 'mesh.cleanup' | 'mesh.voxel_remesh' | 'uv.unwrap' | 'render.optimize' | 'mesh.compress' | 'texture.optimize' | 'mesh.prepare' | 'mesh.repart';
/** A pixel of a view, from its upper left corner. */
export type Click = [x: number, y: number];
export type MeshParameters = Record<string, number | boolean | string | Click[]>;
/** Clicks in one view, on the part and beside it. */
export type RepartParameters = { view: number; include: Click[]; exclude: Click[] };

/** The pictures of a model in which a part is selected. */
export type RepartViews = Schema['RepartViews'];

export type HuggingFaceAccess = Schema['HuggingFaceAccess'];
export type HuggingFaceConnectionStatus = Schema['HuggingFaceConnection'];
export type HuggingFaceBrowserLogin = Schema['LoginView'];
export type RuntimeBackendId = `${'pixal3d' | 'trellis2' | 'triposg' | 'trellis-text' | 'geosam2' | 'lato2'}-${Schema['Accelerator']}`;
export type OptionalPackage = Schema['OptionalPackage'];

type GenerationValue = number | string | boolean;
type OptionConditions = Record<string, (GenerationValue | null)[]>;

/** A setting of a local or a cloud model. */
export interface GenerationParameter {
  id: string;
  label: string;
  description?: string | null;
  section?: string;
  tuning?: boolean;
  single_view_only?: boolean;
  kind: 'fixed' | 'number' | Schema['Kind'];
  default: GenerationValue | null;
  values?: (number | string)[];
  min?: number | null;
  max?: number | null;
  max_chars?: number | null;
  requires?: OptionConditions;
  variants?: {
    when: OptionConditions;
    default?: GenerationValue | null;
    values?: (number | string)[];
    min?: number | null;
    max?: number | null;
  }[];
}

export type GenerationInputMode = Schema['GenerationInputMode'];
export type GenerationInput = Schema['GenerationInput'];
export type GenerationViewMode = Schema['GenerationViewMode'];
export type PosedViewMode = Exclude<GenerationViewMode, 'single'>;
export type OrbitCamera = Schema['OrbitCamera'];
export type PosedGenerationInput = Narrow<Schema['PosedGenerationInput'], { mode: PosedViewMode }>;
export type GenerationTuning = Record<string, GenerationValue>;
export type GenerationParameters = Narrow<Omit<Schema['GenerationOptions'], 'backend_id'>, { tuning?: GenerationTuning }>;

export interface GenerationProfile {
  id: string;
  parameters: GenerationParameter[];
  input_modes?: GenerationInputMode[];
  view_modes?: GenerationViewMode[];
  max_views?: number;
}

/** A model to choose in the generation form, with the backend that runs it. */
export interface GenerationModel extends GenerationProfile {
  modelId: string;
  label: string;
  optionalPackages: OptionalPackage[];
  installedPackages: OptionalPackage[];
  ready: boolean;
  setupMessage?: string;
  output?: Schema['ModelOutput'] | null;
  input_modes: GenerationInputMode[];
  view_modes: GenerationViewMode[];
  max_views: number;
  cloud?: CloudModel;
}

export type CloudModel = Narrow<Schema['CloudModel'], {
  parameters: Partial<Record<GenerationInputMode, GenerationParameter[]>>;
}>;
export type ModelBackend = Narrow<Schema['BackendStatus'], { generation?: GenerationProfile | null }>;
export type RuntimeInfo = Narrow<Schema['RuntimeReport'], {
  cloud_models: CloudModel[];
  model_backends: ModelBackend[];
}>;

export type Job = Narrow<Schema['Job'], {
  parameters?: {
    input_mode?: GenerationInputMode; backend_id?: string; provider?: CloudModel['provider'];
    cloud_task_id?: string; cloud_conversion_task_id?: string; cloud_asset_id?: string; recovery_of?: string;
    seed?: number;
    /** The same for all models that were requested together. */
    batch_id?: string;
  };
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
  /** When a running job should be done. Set by Studio from `remaining_ms`. */
  expected_end?: number;
}>;
export type JobCommand = Schema['JobCommand'];
export type JobStep = Schema['JobStep'];

export interface SimplificationReport {
  triangles_before: number;
  triangles_after: number;
  target_triangles: number;
  geometric_error: number;
  optimized_primitives: number;
  preserved: string[];
  warnings: string[];
}
