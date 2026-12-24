import { useRef, useState } from 'react';
import type { MeshHarborApi } from './api';
import { importAssetBatch, MAX_ASSET_IMPORT_FILES, planAssetImportUiCompletion, type AssetImportBatchResult, type AssetImportProgress } from './asset-import';
import type { AssetImportPurpose } from './GenerationInspector';
import { EMPTY_ASSET_BROWSER_FILTERS } from './inventory';
import type { StudioActivity } from './JobsPanel';
import { notify } from './notify';
import type { Asset } from './types';
import type { AssetLibrary } from './useAssetLibrary';
import type { useAssetSelection } from './useAssetSelection';
import type { GenerationForm } from './useGenerationForm';

/** Imports files into the library, and into the generation form if they are its references. */
export function useAssetImport({ api, connected, busy, setBusy, library, selection, form, onOffline, onShow }: {
  api: MeshHarborApi;
  connected: boolean;
  busy: boolean;
  setBusy: (busy: boolean) => void;
  library: AssetLibrary;
  selection: ReturnType<typeof useAssetSelection>;
  form: GenerationForm;
  onOffline: () => void;
  /** Opens an imported asset that the user is not looking away from. */
  onShow: (asset: Asset, file: File | undefined) => void;
}) {
  const [progress, setProgress] = useState<AssetImportProgress | null>(null);
  const inFlight = useRef(false);
  const startedAt = useRef(0);

  function applyReferences(purpose: Exclude<AssetImportPurpose, 'library'>, result: AssetImportBatchResult<Asset>) {
    const images = result.assets.filter(asset => asset.kind === 'image');
    if (purpose === 'reference') {
      if (images.length) form.setSource(images[0]);
    } else if (images.length === result.attemptedCount && result.failures.length === 0) {
      form.placeImages(purpose.mode, images, purpose.index);
    } else {
      notify('warning', 'The reference mapping was kept unchanged because not every image imported successfully.');
    }
  }

  async function importFiles(chosen: FileList | File[], purpose: AssetImportPurpose = 'library') {
    // A picker's FileList is live and empties when its input is reset for the
    // next pick, so copy it before the first await.
    const files = Array.from(chosen);
    if (files.length === 0) return;
    if (inFlight.current) {
      notify('warning', 'An import batch is already running. These additional files were not queued.');
      return;
    }
    if (busy) {
      notify('warning', 'Wait for the current Studio operation to finish before importing files.');
      return;
    }
    if (!connected) {
      onOffline();
      notify('warning', 'Start the local engine before importing files.');
      return;
    }
    if (purpose !== 'library' && files.some(file => !/\.(png|jpe?g)$/i.test(file.name))) {
      notify('warning', 'Generation references must be PNG or JPEG images.');
      return;
    }
    if (typeof purpose === 'object' && (purpose.index !== undefined ? files.length !== 1 : files.length < 2 || files.length > purpose.maxViews)) {
      notify('warning', purpose.index === undefined ? `Choose 2–${purpose.maxViews} images.` : 'Choose one image for this view.');
      return;
    }

    inFlight.current = true;
    startedAt.current = Date.now();
    const startNotice = window.setTimeout(() => notify('info', 'Import in progress.'), 500);
    const snapshot = () => ({
      selectedId: selection.selectedIdRef.current,
      filters: { ...library.filtersRef.current },
      searchInput: library.searchInputRef.current,
      browserInteractionRevision: library.browserRevision.current,
      selectionInteractionRevision: selection.revision.current,
    });
    const started = snapshot();
    setBusy(true);
    try {
      let firstUpload: File | undefined;
      const result = await importAssetBatch(files, async (file, kind) => {
        const asset = await (kind === 'image' ? api.importImage(file) : api.importModel(file));
        firstUpload ??= file;
        return asset;
      }, setProgress);
      let filtersToRefresh = library.filtersRef.current;
      if (result.assets.length > 0) {
        library.add(result.assets);
        const current = snapshot();
        const plan = planAssetImportUiCompletion(started, current);
        if (purpose !== 'library') applyReferences(purpose, result);
        else {
          if (plan.selectFirstImportedAsset) onShow(result.assets[0], firstUpload);
          if (plan.resetFilters) {
            filtersToRefresh = { ...EMPTY_ASSET_BROWSER_FILTERS, kind: current.filters.kind };
            library.setSearchInput('');
          }
        }
      }
      // Reconcile ambiguous failures where the server may have stored an asset
      // before the response was lost, without ever replaying the upload.
      const refreshError = result.attemptedCount > 0 ? await library.requestPage(filtersToRefresh, false) ?? null : null;
      announceImport(result, Math.min(files.length, MAX_ASSET_IMPORT_FILES), refreshError);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not import these files.');
    } finally {
      window.clearTimeout(startNotice);
      inFlight.current = false;
      setProgress(null);
      setBusy(false);
    }
  }

  const activity: StudioActivity | null = progress ? {
    title: 'Import assets',
    stage: `Importing ${progress.current} of ${progress.total}: ${progress.fileName}`,
    startedAt: startedAt.current,
  } : null;
  return { importFiles: (files: FileList | File[], purpose?: AssetImportPurpose) => void importFiles(files, purpose), activity };
}

function announceImport(result: AssetImportBatchResult<Asset>, considered: number, refreshError: string | null) {
  const summary = result.assets.length > 0 ? [result.assets.length === considered
    ? `Imported ${result.assets.length} file${result.assets.length === 1 ? '' : 's'}.`
    : `Imported ${result.assets.length} of ${considered} files.`] : [];
  const shownFailures = result.failures.slice(0, 3);
  if (shownFailures.length > 0) {
    const failureText = shownFailures.map(failure => {
      const detail = failure.message.length > 180 ? `${failure.message.slice(0, 180)}…` : failure.message;
      return `${failure.fileName}: ${detail}`;
    }).join(' ');
    const moreFailures = result.failures.length - shownFailures.length;
    summary.push(result.failures.length === 1 ? failureText : `Could not import ${result.failures.length} files: ${failureText}${moreFailures > 0 ? ` And ${moreFailures} more.` : ''}`);
  }
  if (result.skippedCount > 0) {
    summary.push(`${result.skippedCount} additional file${result.skippedCount === 1 ? ' was' : 's were'} not processed; the per-batch limit is ${MAX_ASSET_IMPORT_FILES}.`);
  }
  if (refreshError) summary.push(refreshError);
  if (result.failures.length > 0 || result.skippedCount > 0 || refreshError) {
    notify(result.assets.length > 0 ? 'warning' : 'error', summary.join(' '));
  } else if (summary.length) {
    notify('success', summary.join(' '));
  }
}
