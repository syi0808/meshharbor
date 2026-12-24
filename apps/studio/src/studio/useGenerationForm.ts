import { useEffect, useMemo, useState } from 'react';
import { isMissingResponse, type MeshHarborApi } from './api';
import { loadGenerationDraft, saveGenerationDraft } from './generation-draft';
import { buildPosedInput, defaultViews, isSavedReference, newView, type ReferenceImage, type ViewDraft } from './GenerationReferences';
import { generationParameters, selectableGenerationProfiles, visibleGenerationParameters } from './GenerationSettings';
import { REPEAT_SUBMISSION_MS } from './submission-keys';
import type { Asset, GenerationInput, GenerationParameters, OptionalPackage, PosedViewMode, RuntimeInfo } from './types';

export const MAX_PROMPT_BYTES = 4096;

/** The image-to-3D form: what is entered, and the request it describes. */
export function useGenerationForm({ api, connected, runtime }: { api: MeshHarborApi; connected: boolean; runtime: RuntimeInfo | null }) {
  const [restored] = useState(loadGenerationDraft);
  const [modelId, setModelId] = useState(restored.modelId);
  const [parameterDrafts, setParameterDrafts] = useState(restored.parameters);
  const [source, setSource] = useState(() => savedReference(restored.reference));
  const [prompt, setPrompt] = useState(restored.prompt);
  const [preferredInputMode, setInputMode] = useState(restored.inputMode);
  const [preferredViewMode, setViewMode] = useState(restored.viewMode);
  const [variantCount, setVariantCount] = useState(1);
  const [viewDrafts, setViewDrafts] = useState<Partial<Record<PosedViewMode, ViewDraft[]>>>(() =>
    mapViews(restored.views, view => ({ ...view, image: savedReference(view.image) })));
  useEffect(() => saveGenerationDraft({
    modelId,
    inputMode: preferredInputMode,
    viewMode: preferredViewMode,
    prompt,
    parameters: parameterDrafts,
    reference: source?.id ?? null,
    views: mapViews(viewDrafts, view => ({ ...view, image: view.image?.id ?? null })),
  }), [modelId, parameterDrafts, preferredInputMode, preferredViewMode, prompt, source, viewDrafts]);

  // Describe references restored from the draft. Replace only the placeholder,
  // so an image chosen in the meantime is kept.
  const savedReferenceIds = [...new Set([source, ...Object.values(viewDrafts).flatMap(views => views.map(view => view.image))]
    .filter(isSavedReference).map(image => image.id))].join(' ');
  useEffect(() => {
    if (!savedReferenceIds || !connected) return;
    const controller = new AbortController();
    void Promise.all(savedReferenceIds.split(' ').map(id => api.derivedAsset(id, controller.signal)
      .then(asset => [id, asset.kind === 'image' && !asset.trashed ? asset : null] as const)
      // Keep the reference after a failed read and try again on reconnect.
      .catch(cause => isMissingResponse(cause) ? [id, null] as const : null))).then(results => {
      if (controller.signal.aborted) return;
      const found = new Map(results.filter(result => result !== null));
      const update = (current: ReferenceImage | null) =>
        isSavedReference(current) && found.has(current.id) ? found.get(current.id) ?? null : current;
      setSource(update);
      setViewDrafts(drafts => mapViews(drafts, view => ({ ...view, image: update(view.image) })));
    });
    return () => controller.abort();
  }, [api, connected, savedReferenceIds]);

  const profiles = useMemo(() => selectableGenerationProfiles(runtime), [runtime]);
  const hasCloud = profiles.some(profile => profile.cloud);
  const profile = profiles.find(candidate => candidate.modelId === modelId)
    ?? profiles.find(candidate => !candidate.cloud && candidate.ready)
    ?? (hasCloud ? undefined : profiles[0]);
  const cloudModel = profile?.cloud;
  const inputModes = profile?.input_modes;
  const inputMode = inputModes?.includes(preferredInputMode) ? preferredInputMode : inputModes?.[0] ?? 'image';
  const viewMode = inputMode === 'image' && profile?.installedPackages.includes('multiview') && profile.view_modes.includes(preferredViewMode)
    ? preferredViewMode : 'single';
  const views = viewMode === 'single' ? [] : viewDrafts[viewMode] ?? defaultViews(viewMode);
  const posedInput = viewMode === 'single' ? null : buildPosedInput(viewMode, views, profile?.max_views ?? 1);
  const assetId = viewMode !== 'single' ? posedInput?.references[0].asset_id
    : isSavedReference(source) ? undefined : source?.id;

  const trimmedPrompt = prompt.trim();
  const invalidPrompt = prompt.includes('\0') || (cloudModel
    ? Array.from(trimmedPrompt).length > cloudModel.prompt_max_chars
    : new TextEncoder().encode(prompt).length > MAX_PROMPT_BYTES);
  const input: GenerationInput | null = inputMode === 'text'
    ? trimmedPrompt && !invalidPrompt ? { kind: 'text', prompt: trimmedPrompt } : null
    : assetId ? { kind: 'image', asset_id: assetId } : null;

  const parametersKey = profile ? cloudModel ? `${profile.id}:${inputMode}` : profile.id : '';
  const parameterDraft = parameterDrafts[parametersKey] ?? {};
  const fields = profile ? visibleGenerationParameters(profile, inputMode, parameterDraft, viewMode !== 'single') : [];
  const parameters = profile ? generationParameters(fields, parameterDraft, !!cloudModel) : null;
  // Estimating the camera needs a model of its own.
  const missingPackage: OptionalPackage | null = parameters?.tuning?.camera_mode === 'auto'
    && !profile?.installedPackages.includes('camera') ? 'camera' : null;
  // Cloud models charge for each result, so they are started one by one.
  const count = cloudModel ? 1 : variantCount;
  const request: { backend: string; input: GenerationInput; parameters: GenerationParameters; count: number } | null
    = profile && input && parameters && !missingPackage
    ? { backend: profile.id, input, parameters: { ...parameters, ...(posedInput ? { view_input: posedInput } : {}) }, count } : null;

  // A fast engine answers before the second half of a double-click, so hold
  // the button for a moment after a submission. Any edit releases it at once.
  const [submitted, setSubmitted] = useState<string | null>(null);
  const submission = JSON.stringify(request);
  useEffect(() => {
    if (submitted === null) return;
    const timer = window.setTimeout(() => setSubmitted(null), REPEAT_SUBMISSION_MS + 100);
    return () => window.clearTimeout(timer);
  }, [submitted]);

  function setViews(mode: PosedViewMode, change: (views: ViewDraft[]) => ViewDraft[]) {
    setViewDrafts(current => ({ ...current, [mode]: change(current[mode] ?? defaultViews(mode)) }));
  }

  return {
    profiles, hasCloud, profile, cloudModel, inputMode, viewMode, views, source, prompt, invalidPrompt,
    parametersKey, parameterDraft, fields, parameters, missingPackage, request, count, setCount: setVariantCount,
    justSubmitted: submitted !== null && submitted === submission,
    markSubmitted: () => setSubmitted(submission),
    chooseModel(id: string) { setModelId(id); setViewMode('single'); },
    setInputMode, setViewMode, setPrompt, setSource, setViews,
    changeParameters(patch: Record<string, string>) {
      setParameterDrafts(current => ({ ...current, [parametersKey]: { ...current[parametersKey], ...patch } }));
    },
    /** Puts an image in the shown form: the reference, or one of the views. */
    attach(image: Asset, index?: number) {
      if (viewMode === 'single') setSource(image);
      else if (index !== undefined) setViews(viewMode, current => replaceImage(current, index, image));
    },
    /** Fills one view, or replaces all views, with imported images. */
    placeImages(mode: PosedViewMode, images: Asset[], index?: number) {
      setViews(mode, current => index === undefined
        ? images.map((image, position) => ({ ...(current[position] ?? newView(position)), image }))
        : replaceImage(current, index, images[0]));
    },
    /** Uses another image wherever the form has this one. */
    exchangeImage(id: string, image: Asset) {
      setSource(current => current?.id === id ? image : current);
      setViewDrafts(drafts => mapViews(drafts, view => view.image?.id === id ? { ...view, image } : view));
    },
    useAsReference(image: Asset) { setSource(image); setViewMode('single'); },
    removeImage(id: string) {
      setSource(current => current?.id === id ? null : current);
      setViewDrafts(drafts => mapViews(drafts, view => view.image?.id === id ? { ...view, image: null } : view));
    },
  };
}

export type GenerationForm = ReturnType<typeof useGenerationForm>;

function savedReference(id: string | null): ReferenceImage | null {
  return id === null ? null : { id, saved: true };
}

function replaceImage(views: ViewDraft[], index: number, image: Asset): ViewDraft[] {
  return views.map((view, position) => position === index ? { ...view, image } : view);
}

function mapViews<View, Next>(
  drafts: Partial<Record<PosedViewMode, View[]>>, change: (view: View) => Next,
): Partial<Record<PosedViewMode, Next[]>> {
  return Object.fromEntries(Object.entries(drafts).map(([mode, views]) => [mode, views.map(change)]));
}
