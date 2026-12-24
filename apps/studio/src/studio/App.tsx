import { CubeIcon } from '@phosphor-icons/react';
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  assetComparisonPairForSelection,
  assetComparisonPairFromJob,
  shouldAutoSelectComparisonResult,
  cancelJobNotice,
  canInspectJobHistoryRecord,
  savedJobAssetId,
  generationLabel,
  isActiveJob,
  isGenerationOperation,
  LatestRequestGuard,
  preferTrackedTerminalJob,
  shouldDeferTrackedJobCompletion,
  resolveComparisonAsset,
  MeshHarborApi,
  type AssetComparisonSide,
} from './api';
import { Button } from '@/components/ui/button';
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { SidebarFooter } from '@/components/ui/sidebar';
import { Toaster } from '@/components/ui/sonner';
import { ActionButton } from './ActionButton';
import { AssetViewer } from './AssetViewer';
import { GenerationInspector } from './GenerationInspector';
import { isSavedReference } from './GenerationReferences';
import { ImportDropZone } from './ImportDropZone';
import { InspectorPanel } from './InspectorPanel';
import { EMPTY_ASSET_BROWSER_FILTERS, mergeCachedAssets } from './inventory';
import { InventoryPanel } from './InventoryPanel';
import { JOB_PAGE_SIZE, generationJobName, jobStage } from './job-activity';
import { JobsPanel, type StudioActivity } from './JobsPanel';
import { meshCapabilities, studioOperationLabel, toolAcceptsMesh } from './mesh-tools';
import { MeshToolInspector } from './MeshToolInspector';
import { notify } from './notify';
import { createPreviewLoader } from './preview-requests';
import { SettingsPage, type RuntimeAction } from './SettingsPage';
import { SignIn } from './SignIn';
import { StartPanel } from './StartPanel';
import { StudioHeader } from './StudioHeader';
import { applyStudioTheme, loadStudioTheme } from './theme';
import { ToolRail } from './ToolRail';
import type { Asset, Job, MeshOperationId, MeshParameters, RuntimeBackendId } from './types';
import { useAssetExport } from './useAssetExport';
import { useAssetImport } from './useAssetImport';
import { useAssetLibrary } from './useAssetLibrary';
import { useAssetSelection } from './useAssetSelection';
import { useBackgroundRemoval } from './useBackgroundRemoval';
import { useComparisonPreview } from './useComparisonPreview';
import { useEngineConnection, useEngineSession } from './useEngineConnection';
import { useEngineResource } from './useEngineResource';
import { useGenerationForm } from './useGenerationForm';
import { useJobDialogs } from './useJobDialogs';
import { useJobFeed } from './useJobFeed';
import { useMeshToolForm } from './useMeshToolForm';
import { EngineConnections } from './useRetryAfterReconnect';
import { jobsFromLocation, useStudioRoute } from './useStudioRoute';
import { useTrackedJob } from './useTrackedJob';
import { VariantPicker } from './VariantPicker';
import { otherVariants, variantJobs } from './variants';
import type { Inspector } from './workbench-state';
import { useWorkbenchSidebar, WorkbenchLayout } from './WorkbenchSidebar';

export function App() {
  const [theme, setTheme] = useState(loadStudioTheme);
  useLayoutEffect(() => { applyStudioTheme(theme); }, [theme]);
  const sidebar = useWorkbenchSidebar(jobsFromLocation() ? 'jobs' : 'inventory');
  const route = useStudioRoute(sidebar);
  const { settingsSection, openSettings } = route;
  const [inspector, setInspector] = useState<Inspector>('generation');

  const api = useMemo(() => new MeshHarborApi(), []);
  const engine = useEngineConnection(api);
  const { connection, connected, connectionRef, events } = engine;
  const runtimeStatus = useEngineResource(connected, useCallback(() => api.runtime(), [api]));
  const operationStatus = useEngineResource(connected, useCallback(() => api.operations(), [api]));
  const { value: runtime, refresh: refreshRuntime } = runtimeStatus;
  const { value: catalog, refresh: refreshOperations } = operationStatus;
  const operations = catalog ?? [];
  const implemented = (id: string) => operations.some(operation => operation.id === id && operation.implemented);
  const detectingTools = runtime?.environment?.detecting === true;
  const wasDetecting = useRef(false);
  useEffect(() => {
    if (wasDetecting.current && runtime && !detectingTools) void refreshOperations();
    wasDetecting.current = detectingTools;
    if (!detectingTools || !connected) return;
    const timer = window.setTimeout(() => void refreshRuntime(), 1000);
    return () => window.clearTimeout(timer);
  }, [connected, detectingTools, refreshOperations, refreshRuntime, runtime]);

  const selection = useAssetSelection();
  const { selectedId, setSelectedId, selectedIdRef, comparisonPair, setComparisonPair, select: selectId, revision: selectionRevision } = selection;
  const library = useAssetLibrary({ api, connected, shownIds: selection.shownIds });
  const { assets, beginConnecting: beginLibraryLoad, settle: settleLibrary, loadFirstPage, receive: receiveJobAsset } = library;
  const [comparisonLoadingSide, setComparisonLoadingSide] = useState<AssetComparisonSide | null>(null);
  const historySelectionGuard = useRef(new LatestRequestGuard());
  const form = useGenerationForm({ api, connected, runtime });
  const generateInFlight = useRef(false);
  const draggedImage = useRef<Asset | null>(null);

  const [busy, setBusy] = useState(false);
  const [job, setJobState] = useState<Job | null>(null);
  const jobRef = useRef<Job | null>(null);
  const [reportJob, setReportJob] = useState<Job | null>(null);
  const [settingsActivity, setSettingsActivity] = useState<StudioActivity | null>(null);
  const {
    recentJobs, historyJobs, historyPage, jobFeedLoaded, jobFeedFailed, selectedPendingJob, pendingSelectionRef, generationResult,
    localGenerationActive, markJobResult, selectPending, rememberJob, trackGeneration, recordStop,
    invalidateFeed, refreshRecentJobs,
  } = useJobFeed({
    api, events, connected, job, jobRef, assetFiltersRef: library.filtersRef,
    onAsset: receiveJobAsset, onFailure: engine.checkLost, operationLabel: studioOperationLabel,
  });
  const setJob = useCallback((next: Job | null) => {
    if (jobRef.current?.id !== next?.id) historySelectionGuard.current.invalidate();
    jobRef.current = next;
    if (next) rememberJob(next);
    setJobState(next);
  }, [rememberJob]);
  const isRunning = isActiveJob(job);
  useTrackedJob({
    api, events, connected, job, jobRef, recentJobs, setJob, setReportJob, refreshRuntime, refreshOperations,
    operationLabel: studioOperationLabel,
  });

  const session = useEngineSession({
    api, engine,
    onStart: useCallback(() => {
      historySelectionGuard.current.invalidate();
      invalidateFeed();
      beginLibraryLoad();
      setComparisonLoadingSide(null);
    }, [beginLibraryLoad, invalidateFeed]),
    load: useCallback(async () => {
      const showFirstPage = await loadFirstPage();
      return () => {
        const items = showFirstPage();
        setSelectedId(current => pendingSelectionRef.current ? null
          : current ?? items.find(item => item.kind === 'mesh')?.id ?? null);
      };
    }, [loadFirstPage, pendingSelectionRef, setSelectedId]),
    onSettled: settleLibrary,
  });

  const selectedAsset = assets.find(asset => asset.id === selectedId) ?? null;
  const activeJobInputAssetId = isRunning ? job.input_asset_id ?? null : null;
  const selectedComparisonPair = assetComparisonPairForSelection(assets, selectedId, comparisonPair, activeJobInputAssetId);
  const comparison = useComparisonPreview({ api, connected, assets, selectedAsset, pair: comparisonPair });
  const shownIds = new Set([
    selectedId,
    comparisonPair?.inputAssetId,
    comparisonPair?.resultAssetId,
    selectedComparisonPair?.inputAssetId,
    selectedComparisonPair?.resultAssetId,
  ].filter((id): id is string => id !== null && id !== undefined));

  const mesh = meshCapabilities(selectedAsset);
  const meshForm = useMeshToolForm({
    api, tool: inspector, asset: selectedAsset, editable: mesh.editable,
    checkInput: !settingsSection && connected && !isRunning && !localGenerationActive,
    canRepart: implemented('mesh.repart'),
  });
  const canSimplify = mesh.editable && meshForm.validTriangleLimit && meshForm.validMaxError && implemented('mesh.simplify');
  const canGenerate = catalog !== null && form.profile?.ready === true
    && (form.cloudModel !== undefined || implemented('model.generate'));
  const referenceNames = new Map(assets.map(asset => [asset.id, asset.name]));
  if (form.source && !isSavedReference(form.source)) referenceNames.set(form.source.id, form.source.name);

  const files = useAssetExport({ api, connected });
  const loadPreview = useMemo(() => createPreviewLoader(
    // Read the connection when a load starts. Depending on it here would reload
    // the open model whenever the engine goes away or comes back.
    (asset, signal) => connectionRef.current === 'connected' ? api.artifact(asset, signal)
      : Promise.reject(new Error('The local MeshHarbor engine is offline.')),
    () => selectedIdRef.current,
  ), [api, connectionRef, selectedIdRef]);

  const selectAssetId = useCallback((assetId: string | null) => {
    selectPending(null);
    selectId(assetId);
  }, [selectId, selectPending]);

  function invalidateHistoryRequests() {
    historySelectionGuard.current.invalidate();
    invalidateFeed();
    setComparisonLoadingSide(null);
  }

  /** Leaves the current model, its comparison and its report. */
  function clearSelection() {
    selectAssetId(null);
    setComparisonPair(null);
    setReportJob(null);
  }

  function selectAsset(asset: Asset) {
    invalidateHistoryRequests();
    setComparisonPair(assetComparisonPairForSelection(mergeCachedAssets([asset], assets), asset.id, comparisonPair));
    selectAssetId(asset.id);
    setReportJob(null);
  }

  function showModelVersion(asset: Asset) {
    library.receive(asset);
    selectAsset(asset);
  }

  function selectPendingModel(pending: Job, reveal = false) {
    invalidateHistoryRequests();
    clearSelection();
    selectPending(pending);
    if (reveal) {
      if (library.filtersRef.current.kind !== 'mesh' || library.filtered || library.searchInputRef.current) {
        library.applyFilters(EMPTY_ASSET_BROWSER_FILTERS);
      }
      sidebar.showPanel('inventory');
    } else if (sidebar.narrow) sidebar.setOpen(false);
  }

  function browseModels() {
    if (library.filters.kind !== 'mesh') library.applyFilters(EMPTY_ASSET_BROWSER_FILTERS);
    sidebar.showPanel('inventory');
  }

  const pendingPreviewJobId = selectedPendingJob?.id;
  const pendingPreviewAssetId = selectedPendingJob ? savedJobAssetId(selectedPendingJob) : undefined;
  useEffect(() => {
    if (!pendingPreviewJobId || !pendingPreviewAssetId || !connected) return;
    const controller = new AbortController();
    markJobResult(pendingPreviewJobId);
    void api.jobResultAsset(pendingPreviewAssetId, controller.signal).then(asset => {
      if (controller.signal.aborted || pendingSelectionRef.current?.id !== pendingPreviewJobId) return;
      receiveJobAsset(asset);
      selectAssetId(asset.id);
    }).catch(cause => {
      if (!controller.signal.aborted && pendingSelectionRef.current?.id === pendingPreviewJobId) {
        notify('error', 'Could not open the generated model. Use View result in Jobs to try again.', cause instanceof Error ? cause.message : undefined);
      }
    });
    return () => controller.abort();
  }, [api, connected, pendingPreviewAssetId, pendingPreviewJobId, pendingSelectionRef, markJobResult, receiveJobAsset, selectAssetId]);

  // Finishing a job unlocks the workspace immediately. Loading its saved
  // model can fail or finish after the user has moved on to something else.
  useEffect(() => {
    if (job?.state !== 'succeeded' || !job.result?.asset_id || job.operation.startsWith('runtime.')) return;
    const controller = new AbortController();
    const started = selectionRevision.current;
    const current = () => !controller.signal.aborted && jobRef.current?.id === job.id;
    markJobResult(job.id);
    void api.jobResultAsset(job.result.asset_id, controller.signal).then(asset => {
      if (!current()) return;
      receiveJobAsset(asset);
      if (started !== selectionRevision.current) return;
      const pair = assetComparisonPairFromJob(job, asset);
      if (!shouldAutoSelectComparisonResult(pair, selectedIdRef.current)) return;
      setComparisonPair(pair);
      setReportJob(job);
      selectAssetId(asset.id);
    }).catch(cause => {
      if (current()) notify('warning', 'Job complete, but the model could not be opened. Use View result in Jobs to try again.',
        cause instanceof Error ? cause.message : undefined);
    });
    return () => controller.abort();
  }, [api, job, markJobResult, receiveJobAsset, selectAssetId, selectedIdRef, selectionRevision, setComparisonPair]);

  async function openRecentJob(jobId: string) {
    const requestId = historySelectionGuard.current.begin();
    setComparisonLoadingSide(null);
    setReportJob(null);
    try {
      // Terminal records in the feed are final. The asset read below
      // still checks the current library state, including Trash.
      const saved = recentJobs.find(record => record.id === jobId);
      const response = saved && !isActiveJob(saved) ? saved : await api.job(jobId);
      if (!historySelectionGuard.current.isCurrent(requestId)) return;
      if (shouldDeferTrackedJobCompletion(jobRef.current, response)) {
        invalidateFeed();
        rememberJob(response);
        notify('info', 'The live status monitor will apply this result.');
        return;
      }
      const latest = preferTrackedTerminalJob(jobRef.current, response);
      if (!canInspectJobHistoryRecord(jobRef.current, latest)) {
        notify('warning', 'Wait for the active job to finish before opening a different saved result.');
        return;
      }

      const savedAssetId = savedJobAssetId(latest);
      let inputAsset: Asset | null = null;
      if (latest.input_asset_id && !savedAssetId && !assets.some(asset => asset.id === latest.input_asset_id)) {
        inputAsset = await api.derivedAsset(latest.input_asset_id);
        if (!historySelectionGuard.current.isCurrent(requestId)) return;
        if (inputAsset.id !== latest.input_asset_id) {
          throw new Error('The saved job input did not match the requested asset.');
        }
      }
      let resultAsset: Asset | null = null;
      if (savedAssetId) {
        resultAsset = await api.jobResultAsset(savedAssetId);
        if (!historySelectionGuard.current.isCurrent(requestId)) return;
        if (!canInspectJobHistoryRecord(jobRef.current, latest)) {
          notify('warning', 'A new job is active. Try viewing the saved result after it finishes.');
          return;
        }
      }

      invalidateFeed();
      rememberJob(latest);
      setComparisonPair(null);
      if (inputAsset) library.add([inputAsset]);
      if (latest.input_asset_id) selectAssetId(latest.input_asset_id);
      if (isActiveJob(latest)) {
        notify('info', jobRef.current?.id === latest.id
          ? 'The current job is still being monitored.'
          : `Last saved state: ${latest.state} · ${jobStage(latest)}. No work was resumed.`);
        return;
      }
      setReportJob(latest.state === 'succeeded' ? latest : null);
      if (resultAsset) {
        setComparisonPair(assetComparisonPairFromJob(latest, resultAsset));
        library.receive(resultAsset);
        selectAssetId(resultAsset.id);
      }
    } catch (cause) {
      if (!historySelectionGuard.current.isCurrent(requestId)) return;
      notify('error', cause instanceof Error ? cause.message : 'Could not load this saved job.');
    }
  }

  async function selectComparisonSide(side: AssetComparisonSide) {
    const pair = selectedComparisonPair;
    if (!pair || !connected || busy || comparisonLoadingSide) return;
    const requestId = historySelectionGuard.current.begin();
    setComparisonPair(pair);
    setComparisonLoadingSide(side);
    try {
      const asset = await resolveComparisonAsset(pair, side, assets, assetId => api.derivedAsset(assetId));
      if (!historySelectionGuard.current.isCurrent(requestId)) return;
      library.add([asset]);
      selectAssetId(asset.id);
    } catch (cause) {
      if (!historySelectionGuard.current.isCurrent(requestId)) return;
      const label = side === 'source' ? 'original' : 'result';
      notify('error', cause instanceof Error ? `Could not load the comparison ${label}. ${cause.message}` : `Could not load the comparison ${label}.`);
    } finally {
      if (historySelectionGuard.current.isCurrent(requestId)) setComparisonLoadingSide(null);
    }
  }

  async function refreshInventory() {
    const problem = await library.requestPage(library.filtersRef.current, false);
    if (problem) notify('error', problem);
  }

  async function updateLibrary(asset: Asset) {
    invalidateHistoryRequests();
    if (asset.trashed) {
      clearSelection();
      form.removeImage(asset.id);
    }
    library.merge(asset);
    await refreshInventory();
  }

  async function forgetTrash() {
    invalidateHistoryRequests();
    // A result opened from Jobs can be in Trash.
    if (selectedAsset?.trashed) clearSelection();
    await refreshInventory();
  }

  async function openStoredAsset(id: string) {
    if (!id || busy || !connected) return;
    if (!/^asset_[a-z0-9_-]+$/i.test(id)) {
      notify('error', 'Enter a stored asset ID starting with asset_.');
      return;
    }
    const revision = selectionRevision.current;
    setBusy(true);
    try {
      const asset = await api.derivedAsset(id);
      if (selectionRevision.current === revision) showModelVersion(asset);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not open this asset.');
    } finally {
      setBusy(false);
    }
  }

  const backgroundRemoval = useBackgroundRemoval(api, rememberJob, (original, cutOut) => {
    library.merge(cutOut);
    form.exchangeImage(original.id, cutOut);
  });

  const imports = useAssetImport({
    api, connected, busy, setBusy, library, selection, form,
    onOffline: () => openSettings('models'),
    onShow: (asset, file) => {
      invalidateHistoryRequests();
      setComparisonPair(null);
      selectAssetId(asset.id);
      if (file && /\.glb$/i.test(file.name)) loadPreview.rememberImport(asset, file);
      setReportJob(null);
    },
  });

  /** Queues a job that the workspace waits for. */
  async function startJob(start: () => Promise<Job>, failure: string, label?: string) {
    invalidateHistoryRequests();
    setBusy(true);
    try {
      const next = await start();
      setJob(next);
      notify('info', `${label ?? studioOperationLabel(next.operation)} ${next.state === 'queued' ? 'queued' : 'started'}.`);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : failure);
    } finally {
      setBusy(false);
    }
  }

  function startEdit(start: (assetId: string) => Promise<Job>, failure = 'Could not start mesh processing.', label?: string) {
    if (!selectedAsset) return;
    setReportJob(null);
    setComparisonPair(null);
    void startJob(() => start(selectedAsset.id), failure, label);
  }

  function simplify() {
    if (!canSimplify) return;
    startEdit(id => api.createSimplifyJob(id, meshForm.targetTriangles, meshForm.maxError),
      'Could not start simplification.', 'Mesh simplification');
  }

  function runMeshOperation(operation: MeshOperationId, parameters: MeshParameters) {
    if (!toolAcceptsMesh(operation, mesh) || (operation === 'mesh.retopology' && !meshForm.inputCheck)) return;
    startEdit(id => api.createMeshOperationJob(id, operation, parameters));
  }

  function startRuntimeAction(start: () => Promise<Job>) {
    if (!busy && !isRunning && connected) void startJob(start, 'Could not start the runtime operation.');
  }

  function runRuntimeAction(backend: RuntimeBackendId, action: RuntimeAction) {
    startRuntimeAction(() => api.installCatalogModel(
      backend, action === 'install-gated', action === 'multiview' || action === 'camera' ? action : 'base',
    ));
  }

  async function generate() {
    const { request } = form;
    if (!request || !canGenerate || busy || !connected || form.justSubmitted || generateInFlight.current) return;
    generateInFlight.current = true;
    setBusy(true);
    try {
      const jobs = await api.createModelGenerationJobs(request.input, request.backend, request.parameters, request.count);
      const nextJob = jobs[0];
      form.markSubmitted();
      jobs.forEach(trackGeneration);
      selectPendingModel(nextJob, true);
      const label = generationLabel(request.input.kind);
      if (nextJob.state === 'succeeded') {
        notify('success', `${label} complete.`);
      } else if (nextJob.state === 'failed') {
        notify('error', `${label} failed.`, nextJob.error?.message);
      } else if (nextJob.state === 'cancelled') {
        notify('info', cancelJobNotice(nextJob));
      } else if (jobs.length > 1) {
        notify('info', `Generating ${jobs.length} models, one after another.`, 'Compare them above the preview when they are done.');
      } else {
        notify('info', `${label} ${nextJob.state === 'queued' ? 'queued' : 'started'}.`,
          nextJob.input_asset_name ?? (request.input.kind === 'image' ? referenceNames.get(request.input.asset_id) : undefined));
      }
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not start generation.');
    } finally {
      generateInFlight.current = false;
      setBusy(false);
    }
  }

  const variants = variantJobs(recentJobs, { job: selectedPendingJob, assetId: selectedId }, assets);

  function showVariant(variant: Job) {
    const asset = assets.find(candidate => candidate.id === variant.result?.asset_id);
    if (asset) selectAsset(asset);
    else selectPendingModel(variant);
  }

  /** Keeps one model of a set: stops the unfinished ones and moves the rest to Trash. */
  async function keepVariant(assetId: string) {
    if (busy || !connected) return;
    const { unfinished, assetIds } = otherVariants(variants, assetId);
    setBusy(true);
    try {
      for (const other of unfinished) recordStop(await api.cancelJob(other.id));
      for (const id of assetIds) library.merge(await api.organize(id, { action: 'trash' }));
      notify('success', 'Kept this model.', assetIds.length ? 'The others are in Trash. Restore them in Inventory → Manage library.' : undefined);
    } catch (cause) {
      notify('error', 'Could not remove the other models.', cause instanceof Error ? cause.message : undefined);
    } finally {
      setBusy(false);
      await refreshInventory();
    }
  }

  function attachInventoryReference(id: string, index?: number) {
    const image = draggedImage.current;
    if (!image || image.id !== id || image.kind !== 'image' || busy || isRunning) return;
    draggedImage.current = null;
    form.attach(image, index);
  }

  function focusPanelHeading() {
    if (!settingsSection && sidebar.open && sidebar.panel === 'jobs' && sidebar.narrow) {
      document.querySelector<HTMLElement>('#workbench-sidebar-drawer [data-slot="sheet-title"]')?.focus();
      return;
    }
    const headingId = settingsSection ? 'settings-heading' : sidebar.open && sidebar.panel === 'jobs'
      ? 'workbench-sidebar-title' : 'workbench-inspector-title';
    document.getElementById(headingId)?.focus();
  }

  async function retryJob(target: Job): Promise<boolean> {
    if (busy || isRunning || !connected) return false;
    setBusy(true);
    try {
      const recover = Boolean(target.parameters?.provider);
      const next = recover ? await api.recoverCloudJob(target.id)
        : await api.retryJob(target.id, target.operation.startsWith('runtime.'));
      if (isGenerationOperation(next.operation)) trackGeneration(next);
      else setJob(next);
      route.setFocusedJobId(next.id);
      if (recover) {
        selectPendingModel(next, true);
        notify('info', 'Checking existing cloud files. No new generation or conversion will be submitted.');
      } else notify('info', `${studioOperationLabel(next.operation)} ${next.state === 'queued' ? 'queued' : 'started'} again.`);
      return true;
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not retry this job.');
      return false;
    } finally {
      setBusy(false);
    }
  }

  const { showDetails, requestStop, requestRetry, dialogs } = useJobDialogs({
    api, events, recentJobs, busy, blocked: isRunning || !connected, focusFallback: focusPanelHeading,
    onRetry: retryJob,
    onStopped: updated => {
      if (jobRef.current?.id === updated.id && isActiveJob(jobRef.current)
        && (updated.state === 'cancelled' || updated.state === 'cancelling')) setJob(updated);
      recordStop(updated);
    },
  });

  async function refreshJobHistory() {
    try {
      if (await refreshRecentJobs()) notify('success', 'Job history refreshed.');
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not refresh job history.');
    }
  }

  const toaster = <Toaster theme={theme} closeButton visibleToasts={3} containerAriaLabel="Notifications"
    offset={{ right: 12, bottom: sidebar.narrow ? 80 : 12 }}
    mobileOffset={{ left: 12, right: 12, bottom: 80 }} />;
  if (connection === 'signed-out') {
    return <EngineConnections value={session.connections}>
      {toaster}
      <SignIn api={api} expired={session.tokenExpired} onSignedIn={session.connect} />
    </EngineConnections>;
  }

  const generatedAssetId = generationResult?.result?.asset_id;
  const inspectorFooter = inspector === 'generation' && (canGenerate || generatedAssetId)
    && <SidebarFooter className="shrink-0 border-t px-4 py-3">
      {canGenerate && <ActionButton disabled={!form.request || busy || form.justSubmitted || !connected}
        onClick={() => void generate()}>{form.count > 1 ? `Generate ${form.count} models` : 'Generate 3D'}</ActionButton>}
      {generationResult && generatedAssetId && <Button variant="secondary" disabled={busy || isRunning}
        onClick={() => void openRecentJob(generationResult.id)}>View generated model</Button>}
    </SidebarFooter>;
  const inspectorPanel = <InspectorPanel tool={inspector} connected={connected} runtime={runtimeStatus} operations={operationStatus} footer={inspectorFooter}>
    {inspector === 'generation'
      ? <GenerationInspector form={form} load={loadPreview} removal={backgroundRemoval} disabled={busy || isRunning}
          unavailable={runtime !== null && catalog !== null && !canGenerate} cloudAvailable={!!runtime?.cloud_models?.length}
          onImport={imports.importFiles} onDropImage={attachInventoryReference} openSettings={openSettings} />
      : <MeshToolInspector tool={inspector} form={meshForm} asset={selectedAsset} mesh={mesh}
          runtime={runtime} operations={operations} connected={connected} busy={busy} runningOperation={isRunning ? job.operation : null}
          canSimplify={canSimplify}
          onChooseModel={browseModels} onSimplify={simplify} onRun={runMeshOperation}
          onRenderViews={() => startEdit(id => api.createRepartViewsJob(id), 'Could not start rendering the views.')}
          openSettings={openSettings} />}
  </InspectorPanel>;

  const libraryPanel = sidebar.panel === 'jobs'
    ? <JobsPanel api={api} events={events} jobs={historyJobs} historyPage={historyPage}
        localActivities={[settingsActivity, imports.activity, files.activity].filter(activity => activity !== null)}
        focusedJobId={route.focusedJobId} selectedGeneration={selectedPendingJob}
        connection={connection} loaded={jobFeedLoaded} unavailable={jobFeedFailed} resultBlocked={isRunning} retryBlocked={busy || isRunning}
        operationLabel={studioOperationLabel} onRefresh={refreshJobHistory} onReconnect={session.reconnect}
        onStop={requestStop} onDetails={showDetails} onRetry={requestRetry}
        onLoadOlder={before => api.jobs(JOB_PAGE_SIZE, { before })}
        onViewResult={id => { if (sidebar.narrow) sidebar.setOpen(false); void openRecentJob(id); }} />
    : <InventoryPanel api={api} library={library} selectedAsset={selectedAsset} shownIds={shownIds}
        pendingJobs={recentJobs.filter(saved => isGenerationOperation(saved.operation) && isActiveJob(saved))}
        selectedPendingId={selectedPendingJob?.id ?? null} sources={referenceNames} loadPreview={loadPreview}
        connected={connected} busy={busy} running={isRunning} downloading={files.downloading}
        onImport={imports.importFiles} onSelect={asset => { selectAsset(asset); if (sidebar.narrow) sidebar.setOpen(false); }}
        onSelectPending={pending => selectPendingModel(pending)}
        onDragImage={image => {
          draggedImage.current = image;
          if (image && !busy && !isRunning) setInspector('generation');
        }}
        onChange={updateLibrary} onEmptied={forgetTrash} onOpenAsset={id => void openStoredAsset(id)} onDownloadArtifact={files.saveArtifact} />;

  return <EngineConnections value={session.connections}>
    {toaster}
    <SettingsPage api={api} section={settingsSection} backendId={route.settingsBackend} runtime={runtime} runtimeFailed={runtimeStatus.failed}
      connection={connection} busy={busy || isRunning}
      jobs={recentJobs} operationLabel={studioOperationLabel} onJobDetails={showDetails}
      theme={theme} onThemeChange={setTheme}
      onVisit={openSettings} onClose={route.closeSettings}
      onOpenJobs={() => route.openJobs()} onActivityChange={setSettingsActivity}
      onReconnect={session.reconnect} onForgetToken={session.authRequired ? session.forgetToken : null}
      onRefreshJobs={refreshRecentJobs} onRuntimeChange={runtimeStatus.update}
      onRuntimeAction={runRuntimeAction} onSetupEnvironment={() => startRuntimeAction(() => api.setupModelEnvironment())} />
    <ImportDropZone hidden={settingsSection !== null} onDrop={imports.importFiles}>
      <StudioHeader sidebar={sidebar} engineAway={engine.away} reconnecting={connection === 'connecting'}
        settingsOpen={settingsSection !== null} settingsTrigger={route.settingsTrigger} onReconnect={session.reconnect}
        onToggleJobs={() => { route.setFocusedJobId(null); sidebar.togglePanel('jobs'); }} onOpenSettings={() => openSettings('models')} />
      <main className="relative flex min-h-0 min-w-0 flex-1 flex-col" data-connection={connection}>
        <h1 className="sr-only">MeshHarbor Studio</h1>
        <WorkbenchLayout state={settingsSection && sidebar.narrow ? { ...sidebar, open: false } : sidebar} inspector={inspectorPanel}
          tools={<ToolRail current={inspector} onChoose={setInspector} />} content={libraryPanel}>
          <section className="@container flex min-h-0 min-w-0 flex-1 flex-col bg-muted dark:bg-neutral-800"
            aria-label={selectedPendingJob ? 'Pending model preview' : selectedAsset ? 'Selected asset' : 'Start a model'}>
            {variants.length > 0 && <VariantPicker variants={variants} disabled={busy || isRunning || !connected}
              shown={variants.find(variant => selectedPendingJob ? variant.id === selectedPendingJob.id : variant.result?.asset_id === selectedId)}
              onShow={showVariant} onKeep={assetId => void keepVariant(assetId)} />}
            {selectedPendingJob ? <Empty className="m-auto min-h-0 w-full overflow-auto">
              <EmptyHeader>
                <EmptyMedia variant="icon"><CubeIcon aria-hidden="true" /></EmptyMedia>
                <EmptyTitle className="wrap-anywhere">{generationJobName(selectedPendingJob, referenceNames)}</EmptyTitle>
                <EmptyDescription role="status">{jobStage(selectedPendingJob)}</EmptyDescription>
              </EmptyHeader>
              <EmptyContent><Button variant="outline" onClick={() => route.openJobs(selectedPendingJob.id)}>View in Jobs</Button></EmptyContent>
            </Empty> : !selectedAsset ? <StartPanel onBrowse={browseModels} onCreate={() => setInspector('generation')} />
              : <AssetViewer api={api} asset={selectedAsset} pair={selectedComparisonPair} comparison={comparison} loadingSide={comparisonLoadingSide}
                  reportJob={reportJob} loadPreview={loadPreview} theme={theme} connected={connected} busy={busy} running={isRunning} files={files}
                  onCompare={side => void selectComparisonSide(side)} onViewVersion={showModelVersion}
                  onUseAsReference={() => {
                    form.useAsReference(selectedAsset);
                    setInspector('generation');
                  }} />}
          </section>
        </WorkbenchLayout>
      </main>
    </ImportDropZone>
    {dialogs}
  </EngineConnections>;
}
