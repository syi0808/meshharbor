import type { GenerationInputMode, GenerationViewMode, PosedViewMode } from './types';

const DRAFT_KEY = 'meshharbor.studio.generation-draft.v1';
const POSED_MODES = ['four', 'six', 'custom'] as const;
const CAMERA_FIELDS = ['azimuth_degrees', 'elevation_degrees', 'distance', 'fov_degrees'] as const;
const MAX_VIEWS = 64;

export type SavedCamera = Record<typeof CAMERA_FIELDS[number], string>;
export type SavedView = { image: string | null; camera: SavedCamera };

/** The generation form as kept for this tab. Images are asset IDs, never file contents. */
export interface GenerationDraft {
  modelId: string;
  inputMode: GenerationInputMode;
  viewMode: GenerationViewMode;
  prompt: string;
  parameters: Record<string, Record<string, string>>;
  reference: string | null;
  views: Partial<Record<PosedViewMode, SavedView[]>>;
}

export const EMPTY_GENERATION_DRAFT: GenerationDraft = {
  modelId: '', inputMode: 'image', viewMode: 'single', prompt: '', parameters: {}, reference: null, views: {},
};

/** Reads a stored draft, falling back field by field for anything unexpected. */
export function decodeGenerationDraft(stored: string | null): GenerationDraft {
  let saved: Record<string, unknown>;
  try { saved = record(JSON.parse(stored ?? 'null')); }
  catch { return EMPTY_GENERATION_DRAFT; }
  const views = record(saved.views);
  return {
    modelId: text(saved.modelId),
    inputMode: saved.inputMode === 'text' ? 'text' : 'image',
    viewMode: POSED_MODES.find(mode => mode === saved.viewMode) ?? 'single',
    prompt: text(saved.prompt),
    parameters: Object.fromEntries(Object.entries(record(saved.parameters)).map(([model, values]) => [
      model, Object.fromEntries(Object.entries(record(values)).filter((entry): entry is [string, string] => typeof entry[1] === 'string')),
    ])),
    reference: assetId(saved.reference),
    views: Object.fromEntries(POSED_MODES.flatMap(mode => {
      const list = views[mode];
      if (!Array.isArray(list) || list.length === 0 || list.length > MAX_VIEWS) return [];
      return [[mode, list.map(view => {
        const camera = record(record(view).camera);
        return {
          image: assetId(record(view).image),
          camera: Object.fromEntries(CAMERA_FIELDS.map(field => [field, text(camera[field])])) as SavedCamera,
        };
      })]];
    })),
  };
}

// Session storage lasts through a refresh and is private to this tab, so two
// tabs can prepare different models.
export function loadGenerationDraft(): GenerationDraft {
  try { return decodeGenerationDraft(window.sessionStorage.getItem(DRAFT_KEY)); }
  catch { return EMPTY_GENERATION_DRAFT; }
}

export function saveGenerationDraft(draft: GenerationDraft) {
  try { window.sessionStorage.setItem(DRAFT_KEY, JSON.stringify(draft)); }
  catch { /* The form still works when storage is full or disabled. */ }
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function assetId(value: unknown): string | null {
  return typeof value === 'string' && value !== '' ? value : null;
}
