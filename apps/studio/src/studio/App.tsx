import { ArrowDownIcon, ArrowsClockwiseIcon, CubeIcon, DownloadSimpleIcon, FileImageIcon, GearSixIcon, ImageSquareIcon, ListChecksIcon, PlusIcon, SlidersHorizontalIcon, SquaresFourIcon, WarningCircleIcon } from '@phosphor-icons/react';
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
  isUnauthorizedResponse,
  LatestRequestGuard,
  preferTrackedTerminalJob,
  shouldDeferTrackedJobCompletion,
  resolveComparisonAsset,
  MeshHarborApi,
  quadTopologyArtifact,
  type AssetComparisonSide,
} from './api';
import { importAssetBatch, MAX_ASSET_IMPORT_FILES, planAssetImportUiCompletion, type AssetImportProgress } from './asset-import';
import { jobReportMatchesAsset, jobResultCardModel, type JobReportCardModel } from './job-report';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { Field, FieldLabel } from '@/components/ui/field';
import { Input } from '@/components/ui/input';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { SidebarFooter, SidebarHeader, SidebarMenu, SidebarMenuButton, SidebarMenuItem } from '@/components/ui/sidebar';
import { Toaster } from '@/components/ui/sonner';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { ActionButton } from './ActionButton';
import { API_TOKEN_KEY, forgetApiToken, loadApiToken } from './api-token';
import { BlenderExport } from './BlenderExport';
import { ModelVersionHistory } from './ModelVersionHistory';
import { AssetGalleryCard } from './AssetGalleryCard';
import { AssetFormatExport } from './AssetFormatExport';
import { DetailLevels } from './DetailLevels';
import { Disclosure } from './Disclosure';
import { EngineEvents } from './engine-events';
import { createPreviewLoader } from './preview-requests';
import { InventorySearch } from './InventorySearch';
import { OperationReport } from './OperationReport';
import { PreviewSurface } from './PreviewSurface';
import { LibraryManager } from './LibraryManager';
import { EMPTY_ASSET_BROWSER_FILTERS, formatSize, inventoryAssetKey, matchesAssetBrowserFilters, mergeCachedAssets } from './inventory';
import { JobsPanel, PendingGenerationCards, type StudioActivity } from './JobsPanel';
import { JOB_PAGE_SIZE, generationJobName, jobStage } from './job-activity';
import { MeshStudy } from './MeshStudy';
import { GenerationInspector, type AssetImportPurpose } from './GenerationInspector';
import { meshCapabilities, meshOperationOptions, studioOperationLabel, toolAcceptsMesh } from './mesh-tools';
import { MeshToolInspector } from './MeshToolInspector';
import { isSavedReference } from './GenerationReferences';
import { HelpTip } from './HelpTip';
import { RetryJobDialog, StopJobDialog } from './JobActionDialogs';
import { JobDetails } from './JobDetails';
import { NotificationHistory } from './NotificationHistory';
import { notify } from './notify';
import { SettingsPage, settingsSectionFromPath, type RuntimeAction, type SettingsSection } from './SettingsPage';
import { SignIn } from './SignIn';
import { applyStudioTheme, loadStudioTheme } from './theme';
import { useWorkbenchSidebar, WorkbenchLayout } from './WorkbenchSidebar';
import { useAssetLibrary } from './useAssetLibrary';
import { useAssetSelection } from './useAssetSelection';
import { useEngineReconnect } from './useEngineReconnect';
import { useEngineResource } from './useEngineResource';
import { useGenerationForm } from './useGenerationForm';
import { useMeshToolForm } from './useMeshToolForm';
import { useTrackedJob } from './useTrackedJob';
import { useJobFeed } from './useJobFeed';
import { EngineConnections } from './useRetryAfterReconnect';
import { formatVersionSizes, shouldHighlightExport, type Inspector } from './workbench-state';
import type { Artifact, Asset, Job, MeshOperationId, ModelFormat, RuntimeBackendId } from './types';

type Connection = 'disconnected' | 'connecting' | 'connected' | 'signed-out';
const ASSET_GALLERY_GRID = 'grid min-w-0 grid-cols-2 gap-2 @min-[380px]:grid-cols-3';
const artifactExtensions: Record<string, string> = {
  'model/gltf-binary': '.glb', 'model/gltf+json': '.gltf', 'application/vnd.autodesk.fbx': '.fbx',
  'model/obj': '.obj', 'model/stl': '.stl', 'model/vnd.usdz+zip': '.usdz', 'model/3mf': '.3mf',
  'application/zip': '.zip', 'image/png': '.png', 'image/jpeg': '.jpg',
};

function jobsFromLocation() {
  return window.location.pathname === '/jobs'
    ? { jobId: new URLSearchParams(window.location.search).get('job') }
    : null;
}

export function App() {
  const [theme, setTheme] = useState(loadStudioTheme);
  useLayoutEffect(() => { applyStudioTheme(theme); }, [theme]);
  const [connection, setConnection] = useState<Connection>('disconnected');
  const [settingsSection, setSettingsSection] = useState(() => settingsSectionFromPath(window.location.pathname));
  const [focusedJobId, setFocusedJobId] = useState(() => jobsFromLocation()?.jobId ?? null);
  const [settingsBackend, setSettingsBackend] = useState<string | null>(null);
  const settingsTrigger = useRef<HTMLButtonElement>(null);
  const sidebar = useWorkbenchSidebar(jobsFromLocation() ? 'jobs' : 'inventory');
  const { showPanel } = sidebar;
  useEffect(() => {
    function onPopState() {
      setSettingsSection(settingsSectionFromPath(window.location.pathname));
      const jobs = jobsFromLocation();
      if (jobs) showPanel('jobs');
      setFocusedJobId(jobs?.jobId ?? null);
    }
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, [showPanel]);
  const api = useMemo(() => new MeshHarborApi(), []);
  const connectionGuard = useRef(new LatestRequestGuard());
  const connectionRef = useRef(connection);
  const updateConnection = useCallback((next: Connection) => {
    connectionRef.current = next;
    setConnection(next);
  }, []);
  // Set from the first failure until the engine answers again, including while reconnecting.
  const [engineAway, setEngineAway] = useState(false);
  const [authRequired, setAuthRequired] = useState(false);
  const [tokenExpired, setTokenExpired] = useState(false);
  const [connections, setConnections] = useState(0);
  const [events] = useState(() => new EngineEvents());
  useEffect(() => connection === 'connected' ? events.connect(signal => api.events(signal)) : undefined, [api, connection, events]);
  // Called when a poll fails. One endpoint may be unavailable while the engine
  // is fine, so only an unanswered health check counts as a lost connection.
  const checkEngineLost = useCallback(async () => {
    if (await api.reachable()) return false;
    if (connectionRef.current === 'connected') {
      updateConnection('disconnected');
      setEngineAway(true);
      notify('error', 'Connection to the local engine was lost.', 'Studio reconnects when the engine is running again. Your selection and settings are kept.');
    }
    return true;
  }, [api, updateConnection]);
  const runtimeStatus = useEngineResource(connection === 'connected', useCallback(() => api.runtime(), [api]));
  const operationStatus = useEngineResource(connection === 'connected', useCallback(() => api.operations(), [api]));
  const { value: runtime, refresh: refreshRuntime } = runtimeStatus;
  const { value: catalog, refresh: refreshOperations } = operationStatus;
  const detectingTools = runtime?.environment?.detecting === true;
  const wasDetecting = useRef(false);
  useEffect(() => {
    if (wasDetecting.current && runtime && !detectingTools) void refreshOperations();
    wasDetecting.current = detectingTools;
    if (!detectingTools || connection !== 'connected') return;
    const timer = window.setTimeout(() => void refreshRuntime(), 1000);
    return () => window.clearTimeout(timer);
  }, [connection, detectingTools, refreshOperations, refreshRuntime, runtime]);

  const operations = catalog ?? [];
  const [storedItemId, setStoredItemId] = useState('');
  const selection = useAssetSelection();
  const { selectedId, setSelectedId, selectedIdRef, comparisonPair, setComparisonPair, select: selectId, revision: selectionRevision } = selection;
  const library = useAssetLibrary({ api, connected: connection === 'connected', shownIds: selection.shownIds });
  const { assets, inventoryAssets, beginConnecting: beginLibraryLoad, settle: settleLibrary, loadFirstPage } = library;
  const [detailsTarget, setDetailsTarget] = useState<Job | null>(null);
  const detailsTrigger = useRef<HTMLButtonElement | null>(null);
  const [comparisonLoadingSide, setComparisonLoadingSide] = useState<AssetComparisonSide | null>(null);
  const form = useGenerationForm({ api, connected: connection === 'connected', runtime });
  const generateInFlight = useRef(false);
  const historySelectionGuard = useRef(new LatestRequestGuard());
  const [job, setJobState] = useState<Job | null>(null);
  const [stopTarget, setStopTarget] = useState<Job | null>(null);
  const [stoppingJob, setStoppingJob] = useState(false);
  const stopTrigger = useRef<HTMLButtonElement | null>(null);
  const [retryTarget, setRetryTarget] = useState<Job | null>(null);
  const retryTrigger = useRef<HTMLButtonElement | null>(null);
  const jobRef = useRef<Job | null>(null);
  const [reportJob, setReportJob] = useState<Job | null>(null);
  const [resolvedPreviewSource, setResolvedPreviewSource] = useState<Asset | null>(null);
  const [busy, setBusy] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const downloadInFlight = useRef(false);
  const [inspector, setInspector] = useState<Inspector>('generation');
  const draggedImage = useRef<Asset | null>(null);
  const [dragging, setDragging] = useState(false);
  const [importProgress, setImportProgress] = useState<AssetImportProgress | null>(null);
  const [settingsActivity, setSettingsActivity] = useState<StudioActivity | null>(null);
  const importStartedAt = useRef(0);
  const backendInstallStartedAt = useRef(0);
  const exportStartedAt = useRef(0);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const inventoryInputRef = useRef<HTMLInputElement>(null);
  const importBatchInFlight = useRef(false);
  const receiveJobAsset = library.receive;
  const {
    recentJobs, historyJobs, historyPage, jobFeedLoaded, jobFeedFailed, selectedPendingJob, pendingSelectionRef, generationResult,
    localGenerationActive, markJobResult, selectPending, rememberJob, trackGeneration, recordStop,
    invalidateFeed, refreshRecentJobs,
  } = useJobFeed({
    api, events, connected: connection === 'connected', job, jobRef, assetFiltersRef: library.filtersRef,
    onAsset: receiveJobAsset, onFailure: checkEngineLost, operationLabel: studioOperationLabel,
  });
  const setJob = useCallback((next: Job | null) => {
    if (jobRef.current?.id !== next?.id) historySelectionGuard.current.invalidate();
    jobRef.current = next;
    if (next) rememberJob(next);
    setJobState(next);
  }, [rememberJob]);
  const selectedAsset = assets.find((asset) => asset.id === selectedId) ?? null;
  const reportCard: JobReportCardModel | null = useMemo(() => {
    if (!jobReportMatchesAsset(reportJob, selectedId)) return null;
    return jobResultCardModel(reportJob);
  }, [reportJob, selectedId]);
  const activeJobInputAssetId = job && isActiveJob(job) ? job.input_asset_id ?? null : null;
  const selectedComparisonPair = assetComparisonPairForSelection(
    assets,
    selectedId,
    comparisonPair,
    activeJobInputAssetId,
  );
  const pinnedAssetIds = new Set([
    selectedId,
    comparisonPair?.inputAssetId,
    comparisonPair?.resultAssetId,
    selectedComparisonPair?.inputAssetId,
    selectedComparisonPair?.resultAssetId,
  ].filter((id): id is string => id !== null && id !== undefined));
  const matchingAssets = inventoryAssets.filter(asset => matchesAssetBrowserFilters(asset, library.filters));
  const shownAssetKeys = new Set(matchingAssets.map(asset => inventoryAssetKey(asset, library.filters)));
  const pinnedKeys = new Set(assets.filter(asset => pinnedAssetIds.has(asset.id)).map(asset => inventoryAssetKey(asset, library.filters)));
  const pinnedAssets = assets.filter(asset => {
    const key = inventoryAssetKey(asset, library.filters);
    if (asset.trashed || asset.kind !== library.filters.kind || (!library.filters.allVersions && asset.model && asset.id !== asset.model.current_asset_id)
      || !pinnedKeys.has(key) || shownAssetKeys.has(key)) return false;
    shownAssetKeys.add(key);
    return true;
  });
  const hasActiveAssetFilters = library.filters.query !== ''
    || library.filters.origin !== 'all' || library.filters.allVersions === true;
  const showLibraryFilters = assets.length > 0 || hasActiveAssetFilters;
  const quadArtifact = quadTopologyArtifact(selectedAsset);
  const cloudExport = selectedAsset?.artifacts.find(artifact => artifact.kind === 'cloud_export');
  const cloudExportFormat = selectedAsset?.metadata.output_format;
  const cloudExportLabel = cloudExportFormat === 'gltf' ? 'glTF' : String(cloudExportFormat ?? '').toUpperCase();
  const mesh = meshCapabilities(selectedAsset);
  const isFbx = selectedAsset?.mime_type === 'application/vnd.autodesk.fbx';
  const quadriflowBackend = runtime?.quadriflow_backend;
  const [installingBackend, setInstallingBackend] = useState(false);
  const isRunning = isActiveJob(job);
  const pendingGenerationJobs = recentJobs.filter(saved => isGenerationOperation(saved.operation) && isActiveJob(saved));

  const meshForm = useMeshToolForm({
    api, tool: inspector, asset: selectedAsset, editable: mesh.editable,
    checkInput: !settingsSection && connection === 'connected' && !isRunning && !localGenerationActive,
  });
  const referenceNames = new Map(assets.map(asset => [asset.id, asset.name]));
  if (form.source && !isSavedReference(form.source)) referenceNames.set(form.source.id, form.source.name);
  const visiblePendingGenerationJobs = pendingGenerationJobs.filter(saved => saved.id === selectedPendingJob?.id
    || (library.filters.origin !== 'original' && generationJobName(saved, referenceNames).toLowerCase().includes(library.filters.query.toLowerCase())));
  const currentDetails = detailsTarget ? recentJobs.find(saved => saved.id === detailsTarget.id) ?? detailsTarget : null;
  const localActivities: StudioActivity[] = [
    ...(settingsActivity ? [settingsActivity] : []),
    ...(importProgress ? [{
      title: 'Import assets',
      stage: `Importing ${importProgress.current} of ${importProgress.total}: ${importProgress.fileName}`,
      startedAt: importStartedAt.current,
    }] : []),
    ...(installingBackend ? [{
      title: 'Install QuadriFlow',
      stage: 'Installing and checking the backend',
      startedAt: backendInstallStartedAt.current,
    }] : []),
    ...(downloading ? [{
      title: 'Export asset',
      stage: 'Reading the local artifact',
      startedAt: exportStartedAt.current,
    }] : []),
  ];
  function openSettings(section: SettingsSection, backendId?: string) {
    setSettingsBackend(backendId ?? null);
    if (sidebar.narrow && sidebar.open) sidebar.setOpen(false);
    const path = `/settings/${section}`;
    if (window.location.pathname !== path) window.history.pushState(null, '', path);
    setSettingsSection(section);
  }

  function closeSettings() {
    window.history.pushState(null, '', '/');
    setSettingsSection(null);
    requestAnimationFrame(() => settingsTrigger.current?.focus());
  }

  function openJobs(jobId?: string) {
    if (settingsSection) {
      window.history.pushState(null, '', '/');
      setSettingsSection(null);
    }
    setFocusedJobId(jobId ?? null);
    sidebar.showPanel('jobs');
  }

  function invalidateHistoryRequests() {
    historySelectionGuard.current.invalidate();
    invalidateFeed();
    setComparisonLoadingSide(null);
  }

  async function refreshJobHistory() {
    try {
      if (await refreshRecentJobs()) notify('success', 'Job history refreshed.');
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not refresh job history.');
    }
  }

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

      const active = isActiveJob(latest);
      const savedAssetId = savedJobAssetId(latest);
      let inputAsset: Asset | null = null;
      if (latest.input_asset_id
        && !savedAssetId
        && !assets.some((asset) => asset.id === latest.input_asset_id)) {
        inputAsset = await api.derivedAsset(latest.input_asset_id);
        if (!historySelectionGuard.current.isCurrent(requestId)) return;
        if (inputAsset.id !== latest.input_asset_id) {
          throw new Error('The saved job input did not match the requested asset.');
        }
      }
      let derived: Asset | null = null;
      if (savedAssetId) {
        derived = await api.jobResultAsset(savedAssetId);
        if (!historySelectionGuard.current.isCurrent(requestId)) return;
        if (!canInspectJobHistoryRecord(jobRef.current, latest)) {
          notify('warning', 'A new job is active. Try viewing the saved result after it finishes.');
          return;
        }
      }

      invalidateFeed();
      rememberJob(latest);

      if (active) {
        setComparisonPair(null);
        if (inputAsset) {
          library.add([inputAsset]);
        }
        if (latest.input_asset_id) {
          selectAssetId(latest.input_asset_id);
        }
        notify('info', jobRef.current?.id === latest.id
          ? 'The current job is still being monitored.'
          : `Last saved state: ${latest.state} · ${jobStage(latest)}. No work was resumed.`);
        return;
      }

      setReportJob(latest.state === 'succeeded' ? latest : null);
      setComparisonPair(null);
      if (inputAsset) {
        library.add([inputAsset]);
      }
      if (latest.input_asset_id) {
        selectAssetId(latest.input_asset_id);
      }
      if (derived) {
        const resultAsset = derived;
        const pair = assetComparisonPairFromJob(latest, resultAsset);
        setComparisonPair(pair);
        library.receive(resultAsset);
        selectAssetId(resultAsset.id);
      }
    } catch (cause) {
      if (!historySelectionGuard.current.isCurrent(requestId)) return;
      notify('error', cause instanceof Error ? cause.message : 'Could not load this saved job.');
    }
  }

  const installQuadriflowBackend = useCallback(async () => {
    if (!quadriflowBackend?.install_available || installingBackend) return;
    backendInstallStartedAt.current = Date.now();
    setInstallingBackend(true);
    notify('info', 'Installing QuadriFlow.');
    try {
      await api.installQuadriflowBackend();
      void refreshRuntime();
      void refreshOperations();
      notify('success', 'QuadriFlow backend installation completed.');
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'QuadriFlow backend installation failed.');
    } finally {
      setInstallingBackend(false);
    }
  }, [api, installingBackend, quadriflowBackend?.install_available, refreshRuntime, refreshOperations]);

  const connect = useCallback(async ({ announce = false, automatic = false, tokenRefused = false } = {}) => {
    const request = connectionGuard.current.begin();
    historySelectionGuard.current.invalidate();
    invalidateFeed();
    beginLibraryLoad();
    setComparisonLoadingSide(null);
    updateConnection('connecting');
    const hadToken = loadApiToken() !== null;
    const signOut = (refused: boolean) => {
      settleLibrary();
      setEngineAway(false);
      setTokenExpired(refused);
      updateConnection('signed-out');
    };
    try {
      const health = await api.health();
      if (!connectionGuard.current.isCurrent(request)) return;
      setAuthRequired(health.auth_required === true);
      if (health.auth_required && !hadToken) return signOut(tokenRefused);
      const showFirstPage = await loadFirstPage();
      if (!connectionGuard.current.isCurrent(request)) return;
      const items = showFirstPage();
      setSelectedId(current => pendingSelectionRef.current ? null
        : current ?? items.find(item => item.kind === 'mesh')?.id ?? null);
      settleLibrary();
      updateConnection('connected');
      setEngineAway(false);
      setConnections(count => count + 1);
      if (announce) notify('success', 'Connected to the local engine.');
    } catch (cause) {
      if (!connectionGuard.current.isCurrent(request)) return;
      if (isUnauthorizedResponse(cause) && hadToken) return signOut(true);
      settleLibrary();
      updateConnection('disconnected');
      setEngineAway(true);
      const message = cause instanceof Error ? cause.message : 'Could not connect to MeshHarbor.';
      if (!automatic) notify('error', 'Could not connect to the local engine.', message);
    }
  }, [api, beginLibraryLoad, invalidateFeed, loadFirstPage, pendingSelectionRef, setSelectedId, settleLibrary, updateConnection]);

  useEffect(() => {
    const requests = connectionGuard.current;
    void connect();
    return () => requests.invalidate();
  }, [connect]);
  useEffect(() => {
    let checking = false;
    // The token expired or was refused, or the engine restarted and now needs one.
    api.onUnauthorized = tokenRefused => {
      if (checking || connectionRef.current !== 'connected') return;
      checking = true;
      void api.health().then(health => {
        if (health.auth_required && connectionRef.current === 'connected') void connect({ tokenRefused });
      }, () => undefined).finally(() => { checking = false; });
    };
    // Follow signing in or out in another tab.
    const onStorage = (event: StorageEvent) => {
      if (event.key !== API_TOKEN_KEY && event.key !== null) return;
      const token = loadApiToken();
      if (authRequired && (connectionRef.current === 'signed-out' ? token : connectionRef.current === 'connected' && !token)) void connect();
    };
    window.addEventListener('storage', onStorage);
    return () => {
      api.onUnauthorized = null;
      window.removeEventListener('storage', onStorage);
    };
  }, [api, authRequired, connect]);
  function forgetToken() {
    forgetApiToken();
    notify('info', 'API token forgotten.');
    void connect();
  }

  useEngineReconnect({
    connected: connection === 'connected',
    waiting: connection === 'disconnected' && engineAway,
    reachable: useCallback(() => api.reachable(), [api]),
    reconnect: useCallback(() => void connect({ announce: true, automatic: true }), [connect]),
  });

  const selectAssetId = useCallback((assetId: string | null) => {
    selectPending(null);
    selectId(assetId);
  }, [selectId, selectPending]);

  function selectPendingModel(pending: Job, reveal = false) {
    invalidateHistoryRequests();
    selectAssetId(null);
    selectPending(pending);
    setComparisonPair(null);
    setReportJob(null);
    if (reveal) {
      if (library.filtersRef.current.kind !== 'mesh' || hasActiveAssetFilters || library.searchInputRef.current) {
        library.applyFilters(EMPTY_ASSET_BROWSER_FILTERS);
      }
      sidebar.showPanel('inventory');
    } else if (sidebar.narrow) sidebar.setOpen(false);
  }

  const pendingPreviewJobId = selectedPendingJob?.id;
  const pendingPreviewAssetId = selectedPendingJob ? savedJobAssetId(selectedPendingJob) : undefined;
  useEffect(() => {
    if (!pendingPreviewJobId || !pendingPreviewAssetId || connection !== 'connected') return;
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
  }, [api, connection, pendingPreviewAssetId, pendingPreviewJobId, pendingSelectionRef, markJobResult, receiveJobAsset, selectAssetId]);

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
  }, [api, job, markJobResult, receiveJobAsset, selectAssetId]);

  useTrackedJob({
    api, events, connected: connection === 'connected', job, jobRef, recentJobs, setJob, setReportJob, refreshRuntime, refreshOperations,
    operationLabel: studioOperationLabel,
  });

  const previewAsset = selectedAsset;
  // Keep the viewing frame while the active job temporarily hides comparison controls.
  const previewPair = assetComparisonPairForSelection(assets, selectedId, comparisonPair);
  const comparisonSourceId = selectedAsset?.kind === 'mesh'
    ? previewPair?.inputAssetId ?? null
    : null;
  const comparisonSourceInLibrary = comparisonSourceId
    ? assets.find((asset) => asset.id === comparisonSourceId) ?? null
    : null;
  useEffect(() => {
    if (!comparisonSourceId || comparisonSourceInLibrary || connection !== 'connected') return;
    let current = true;
    void api.derivedAsset(comparisonSourceId).then((source) => {
      if (current && source.id === comparisonSourceId) setResolvedPreviewSource(source);
    }).catch(() => {
      // The preview remains usable without shared framing. Selecting Original will surface a load error if necessary.
    });
    return () => { current = false; };
  }, [api, comparisonSourceId, comparisonSourceInLibrary, connection]);
  const previewSource = comparisonSourceInLibrary
    ?? (resolvedPreviewSource?.id === comparisonSourceId ? resolvedPreviewSource : null);
  const comparisonResultId = previewPair?.resultAssetId;
  const previewComparison = previewSource?.kind === 'mesh' && comparisonResultId
    && (selectedId === previewSource.id || selectedId === comparisonResultId)
    && assets.some((asset) => asset.id === comparisonResultId
      && asset.kind === 'mesh' && asset.source_asset_id === previewSource.id)
    ? {
      groupId: `${previewSource.id}:${comparisonResultId}`,
      sourceAsset: previewSource,
      resultAssetId: comparisonResultId,
      side: selectedId === previewSource.id ? 'source' as const : 'result' as const,
    }
    : null;

  const loadPreview = useMemo(() => createPreviewLoader(
    // Read the connection when a load starts. Depending on it here would reload
    // the open model whenever the engine goes away or comes back.
    (asset, signal) => connectionRef.current === 'connected' ? api.artifact(asset, signal)
      : Promise.reject(new Error('The local MeshHarbor engine is offline.')),
    () => selectedIdRef.current,
  ), [api]);
  const reportPreviewError = useCallback((message: string) => notify('error', `Preview: ${message}`), []);

  async function updateLibrary(asset: Asset) {
    invalidateHistoryRequests();
    if (asset.trashed) {
      selectAssetId(null);
      setComparisonPair(null);
      setReportJob(null);
      form.removeImage(asset.id);
    }
    library.merge(asset);
    const problem = await library.requestPage(library.filtersRef.current, false);
    if (problem) notify('error', problem);
  }

  async function forgetTrash() {
    invalidateHistoryRequests();
    // A result opened from Jobs can be in Trash.
    if (selectedAsset?.trashed) {
      selectAssetId(null);
      setComparisonPair(null);
      setReportJob(null);
    }
    const problem = await library.requestPage(library.filtersRef.current, false);
    if (problem) notify('error', problem);
  }

  function selectAsset(asset: Asset) {
    invalidateHistoryRequests();
    const pair = assetComparisonPairForSelection(mergeCachedAssets([asset], assets), asset.id, comparisonPair);
    setComparisonPair(pair);
    selectAssetId(asset.id);
    setReportJob(null);
  }

  function showModelVersion(asset: Asset) {
    library.receive(asset);
    selectAsset(asset);
  }

  async function selectComparisonSide(side: AssetComparisonSide) {
    const pair = selectedComparisonPair;
    if (!pair || connection !== 'connected' || busy || comparisonLoadingSide) return;
    const requestId = historySelectionGuard.current.begin();
    setComparisonPair(pair);
    setComparisonLoadingSide(side);
    try {
      const asset = await resolveComparisonAsset(pair, side, assets, (assetId) => api.derivedAsset(assetId));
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

  async function importFiles(selection: FileList | File[], purpose: AssetImportPurpose = 'library') {
    // A picker's FileList is live and empties when its input is reset for the
    // next pick, so copy it before the first await.
    const files = Array.from(selection);
    if (files.length === 0) return;
    if (importBatchInFlight.current) {
      notify('warning', 'An import batch is already running. These additional files were not queued.');
      return;
    }
    if (busy) {
      notify('warning', 'Wait for the current Studio operation to finish before importing files.');
      return;
    }
    if (connection !== 'connected') {
      openSettings('models');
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

    importBatchInFlight.current = true;
    importStartedAt.current = Date.now();
    const startNotice = window.setTimeout(() => notify('info', 'Import in progress.'), 500);
    const snapshot = () => ({
      selectedId: selectedIdRef.current,
      filters: { ...library.filtersRef.current },
      searchInput: library.searchInputRef.current,
      browserInteractionRevision: library.browserRevision.current,
      selectionInteractionRevision: selectionRevision.current,
    });
    const started = snapshot();
    setBusy(true);
    try {
      let firstUpload: File | undefined;
      const result = await importAssetBatch(files, async (file, kind) => {
        const asset = await (kind === 'image' ? api.importImage(file) : api.importModel(file));
        firstUpload ??= file;
        return asset;
      }, setImportProgress);
      let refreshError: string | null = null;
      let filtersToRefresh = library.filtersRef.current;
      if (result.assets.length > 0) {
        library.add(result.assets);
        const current = snapshot();
        const plan = planAssetImportUiCompletion(started, current);
        if (purpose === 'reference') {
          const reference = result.assets.find(asset => asset.kind === 'image');
          if (reference) form.setSource(reference);
        } else if (typeof purpose === 'object') {
          const images = result.assets.filter(asset => asset.kind === 'image');
          if (images.length === result.attemptedCount && result.failures.length === 0) {
            form.placeImages(purpose.mode, images, purpose.index);
          } else {
            notify('warning', 'The reference mapping was kept unchanged because not every image imported successfully.');
          }
        } else if (plan.selectFirstImportedAsset) {
          invalidateHistoryRequests();
          setComparisonPair(null);
          selectAssetId(result.assets[0].id);
          if (firstUpload && /\.glb$/i.test(firstUpload.name)) loadPreview.rememberImport(result.assets[0], firstUpload);
          setReportJob(null);
        }

        if (purpose === 'library' && plan.resetFilters) {
          filtersToRefresh = { ...EMPTY_ASSET_BROWSER_FILTERS, kind: current.filters.kind };
          library.setSearchInput('');
        }
      }
      if (result.attemptedCount > 0) {
        // Reconcile ambiguous failures where the server may have stored an asset
        // before the response was lost, without ever replaying the upload.
        refreshError = await library.requestPage(filtersToRefresh, false) ?? null;
      }

      const consideredCount = Math.min(files.length, MAX_ASSET_IMPORT_FILES);
      const summaryParts = result.assets.length > 0 ? [result.assets.length === consideredCount
        ? `Imported ${result.assets.length} file${result.assets.length === 1 ? '' : 's'}.`
        : `Imported ${result.assets.length} of ${consideredCount} files.`] : [];
      const shownFailures = result.failures.slice(0, 3);
      if (shownFailures.length > 0) {
        const failureText = shownFailures.map((failure) => {
          const detail = failure.message.length > 180 ? `${failure.message.slice(0, 180)}…` : failure.message;
          return `${failure.fileName}: ${detail}`;
        }).join(' ');
        const moreFailures = result.failures.length - shownFailures.length;
        summaryParts.push(result.failures.length === 1 ? failureText : `Could not import ${result.failures.length} files: ${failureText}${moreFailures > 0 ? ` And ${moreFailures} more.` : ''}`);
      }
      if (result.skippedCount > 0) {
        summaryParts.push(`${result.skippedCount} additional file${result.skippedCount === 1 ? ' was' : 's were'} not processed; the per-batch limit is ${MAX_ASSET_IMPORT_FILES}.`);
      }
      if (refreshError) summaryParts.push(refreshError);
      const summary = summaryParts.join(' ');
      if (result.failures.length > 0 || result.skippedCount > 0 || refreshError) {
        notify(result.assets.length > 0 ? 'warning' : 'error', summary);
      } else {
        if (summary) notify('success', summary);
      }
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not import these files.');
    } finally {
      window.clearTimeout(startNotice);
      importBatchInFlight.current = false;
      setImportProgress(null);
      setBusy(false);
    }
  }

  async function simplify() {
    if (!selectedAsset || !canSimplify) return;
    invalidateHistoryRequests();
    setBusy(true);
    setReportJob(null);
    setComparisonPair(null);
    try {
      const nextJob = await api.createSimplifyJob(selectedAsset.id, meshForm.targetTriangles, meshForm.maxError);
      setJob(nextJob);
      notify('info', `Mesh simplification ${nextJob.state === 'queued' ? 'queued' : 'started'}.`);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not start simplification.');
    } finally {
      setBusy(false);
    }
  }

  async function runMeshOperation(operation: MeshOperationId, parameters: Record<string, number | boolean | string> = {}) {
    if (!selectedAsset || !toolAcceptsMesh(operation, mesh) || (operation === 'mesh.retopology' && !meshForm.inputCheck)) return;
    invalidateHistoryRequests();
    setBusy(true);
    setReportJob(null);
    setComparisonPair(null);
    try {
      const nextJob = await api.createMeshOperationJob(selectedAsset.id, operation, parameters);
      setJob(nextJob);
      notify('info', `${studioOperationLabel(operation)} ${nextJob.state === 'queued' ? 'queued' : 'started'}.`);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not start mesh processing.');
    } finally {
      setBusy(false);
    }
  }

  async function generate() {
    const { request } = form;
    if (!request || !canGenerate || busy || connection !== 'connected' || form.justSubmitted || generateInFlight.current) return;
    generateInFlight.current = true;
    setBusy(true);
    try {
      const nextJob = await api.createModelGenerationJob(request.input, request.backend, request.parameters);
      form.markSubmitted();
      trackGeneration(nextJob);
      selectPendingModel(nextJob, true);
      const label = generationLabel(request.input.kind);
      if (nextJob.state === 'succeeded') {
        notify('success', `${label} complete.`);
      } else if (nextJob.state === 'failed') {
        notify('error', `${label} failed.`, nextJob.error?.message);
      } else if (nextJob.state === 'cancelled') {
        notify('info', cancelJobNotice(nextJob));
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

  async function startRuntimeAction(start: () => Promise<Job>) {
    if (busy || isRunning || connection !== 'connected') return;
    invalidateHistoryRequests();
    setBusy(true);
    try {
      const nextJob = await start();
      setJob(nextJob);
      notify('info', `${studioOperationLabel(nextJob.operation)} ${nextJob.state === 'queued' ? 'queued' : 'started'}.`);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not start the runtime operation.');
    } finally {
      setBusy(false);
    }
  }

  function runRuntimeAction(backend: RuntimeBackendId, action: RuntimeAction) {
    void startRuntimeAction(() => api.installCatalogModel(
      backend, action === 'install-gated', action === 'multiview' ? 'multiview' : 'base',
    ));
  }

  async function downloadBlob(load: () => Promise<Blob | { blob: Blob; filename: string }>, fileName: (blob: Blob) => string, label: string) {
    if (downloadInFlight.current || connection !== 'connected') return;
    downloadInFlight.current = true;
    exportStartedAt.current = Date.now();
    setDownloading(true);
    const startNotice = window.setTimeout(() => notify('info', 'Preparing export.', label), 500);
    try {
      const result = await load();
      const { blob, filename } = result instanceof Blob ? { blob: result, filename: fileName(result) } : result;
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = filename;
      anchor.click();
      notify('success', `Export started: ${anchor.download}`);
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not download this asset.');
    } finally {
      window.clearTimeout(startNotice);
      downloadInFlight.current = false;
      setDownloading(false);
    }
  }

  function downloadResult(artifact?: Artifact) {
    if (!selectedAsset) return;
    const stem = selectedAsset.name.replace(/\.[^.]+$/, '');
    const filename = !artifact ? selectedAsset.name : artifact.kind === 'cloud_export'
      ? `${stem}${artifact.mime_type === 'model/gltf-binary' ? '-export' : ''}${artifactExtensions[artifact.mime_type] ?? ''}`
      : artifact.kind.startsWith('lod_') ? `${stem}-${artifact.kind.replace('_', '')}.glb` : `${stem}-quads.obj`;
    return downloadBlob(() => artifact ? api.downloadArtifact(artifact) : api.artifact(selectedAsset), () => filename, filename);
  }

  function convertAsset(format: ModelFormat) {
    if (!selectedAsset) return;
    return downloadBlob(() => api.exportModel(selectedAsset.id, format), () => selectedAsset.name, selectedAsset.name);
  }

  async function openStoredAsset(id: string) {
    if (!id || busy || connection !== 'connected') return;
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

  function downloadStoredArtifact(id: string) {
    if (!/^artifact_[a-z0-9_-]+$/i.test(id)) {
      notify('error', 'Enter a stored artifact ID starting with artifact_.');
      return;
    }
    return downloadBlob(() => api.downloadArtifactById(id), blob => id + (artifactExtensions[blob.type] ?? ''), id);
  }

  function requestStop(target: Job, trigger: HTMLButtonElement) {
    stopTrigger.current = trigger;
    setStopTarget(target);
  }

  function showJobDetails(target: Job, trigger: HTMLButtonElement) {
    detailsTrigger.current = trigger;
    setDetailsTarget(target);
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

  async function retryJob() {
    if (!retryTarget || busy || isRunning || connection !== 'connected') return;
    setBusy(true);
    try {
      const recover = Boolean(retryTarget.parameters?.provider);
      const next = recover ? await api.recoverCloudJob(retryTarget.id)
        : await api.retryJob(retryTarget.id, retryTarget.operation.startsWith('runtime.'));
      if (isGenerationOperation(next.operation)) {
        trackGeneration(next);
      } else {
        setJob(next);
      }
      setFocusedJobId(next.id);
      setRetryTarget(null);
      if (recover) {
        selectPendingModel(next, true);
        notify('info', 'Checking existing cloud files. No new generation or conversion will be submitted.');
      } else notify('info', `${studioOperationLabel(next.operation)} ${next.state === 'queued' ? 'queued' : 'started'} again.`);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not retry this job.');
    } finally {
      setBusy(false);
    }
  }

  async function stopJob() {
    if (!stopTarget || stoppingJob) return;
    setStoppingJob(true);
    try {
      const queuedOnly = stopTarget.state === 'queued';
      const updated = await api.cancelJob(stopTarget.id, queuedOnly);
      if (jobRef.current?.id === updated.id && isActiveJob(jobRef.current)) {
        if (updated.state === 'cancelled' || updated.state === 'cancelling') setJob(updated);
      }
      recordStop(updated);
      const alreadyStarted = queuedOnly && updated.state !== 'queued' && updated.state !== 'cancelled';
      notify(updated.state === 'cancelled' ? 'success' : !alreadyStarted && updated.state === 'cancelling' ? 'info' : 'warning',
        alreadyStarted ? 'The job already started and was not removed.' : cancelJobNotice(updated), stopTarget.input_asset_name ?? undefined);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not stop this job.');
    } finally {
      setStoppingJob(false);
      setStopTarget(null);
    }
  }

  const canSimplify = mesh.editable && meshForm.validTriangleLimit && meshForm.validMaxError
    && operations.some(operation => operation.id === 'mesh.simplify' && operation.implemented);
  const canGenerate = catalog !== null && form.profile?.ready === true
    && (form.cloudModel !== undefined || operations.some(operation => operation.id === 'model.generate' && operation.implemented));
  const isComparingResult = selectedComparisonPair
    ? selectedComparisonPair.resultAssetId === selectedId
    : Boolean(selectedAsset?.source_asset_id || selectedAsset?.model?.generated);
  const activeView: AssetComparisonSide = isComparingResult ? 'result' : 'source';
  const openInspector = inspector;
  const comparisonResult = previewComparison
    ? assets.find(asset => asset.id === previewComparison.resultAssetId)
    : null;
  const beforeTriangles = previewComparison?.sourceAsset.metadata.triangles;
  const afterTriangles = comparisonResult?.metadata.triangles;
  const comparisonSizes = previewComparison && comparisonResult
    ? formatVersionSizes(previewComparison.sourceAsset.byte_size, comparisonResult.byte_size)
    : null;
  const showVersionStats = previewComparison && comparisonResult
    && (typeof beforeTriangles === 'number' || comparisonSizes);
  const meshTool = meshOperationOptions.find(tool => tool.id === openInspector);
  const inspectorTitle = meshTool?.title ?? (openInspector === 'generation' ? 'Generate model' : 'Optimize mesh');
  const exportIsPrimary = shouldHighlightExport(activeView, isRunning, connection === 'connected');

  function renderAssetCard(asset: Asset) {
    return <AssetGalleryCard key={inventoryAssetKey(asset, library.filters)} asset={asset} loadPreview={loadPreview} showVersion={library.filters.allVersions}
      selected={selectedAsset !== null && inventoryAssetKey(asset, library.filters) === inventoryAssetKey(selectedAsset, library.filters)}
      onDragImage={image => {
        draggedImage.current = image;
        if (image && !busy && !isRunning) setInspector('generation');
      }}
      onSelect={() => { selectAsset(asset); if (sidebar.narrow) sidebar.setOpen(false); }} />;
  }

  function attachInventoryReference(id: string, index?: number) {
    const image = draggedImage.current;
    if (!image || image.id !== id || image.kind !== 'image' || busy || isRunning) return;
    draggedImage.current = null;
    form.attach(image, index);
  }

  function inspectorBody() {
    const usesModelTools = openInspector === 'generation' || openInspector === 'mesh.retopology_lato2';
    const needsRuntime = usesModelTools || openInspector === 'mesh.retopology';
    return <>
      {connection === 'connected' && usesModelTools && detectingTools && <p role="status" className="p-4 text-xs">Checking local Python and uv tools…</p>}
      {connection === 'connected' && needsRuntime && !runtime && <div className="grid gap-2 p-4 text-xs" role="status">
        {runtimeStatus.failed ? <>
          Runtime status unavailable. Existing GLBs can still be opened and exported.
          <Button size="sm" variant="outline" onClick={() => void refreshRuntime()}>Retry runtime status</Button>
        </> : 'Checking runtime status…'}
      </div>}
      {connection === 'connected' && !catalog && <div className="grid gap-2 p-4 text-xs" role="status">
        {operationStatus.failed ? <>
          The list of available operations could not be loaded.
          <Button size="sm" variant="outline" onClick={() => void refreshOperations()}>Retry operations</Button>
        </> : 'Checking available operations…'}
      </div>}
      {openInspector === 'generation' && <GenerationInspector form={form} load={loadPreview} disabled={busy || isRunning}
        unavailable={runtime !== null && catalog !== null && !canGenerate} cloudAvailable={!!runtime?.cloud_models?.length}
        onImport={(files, purpose) => void importFiles(files, purpose)} onDropImage={attachInventoryReference} openSettings={openSettings} />}
      {openInspector !== 'generation' && <MeshToolInspector tool={openInspector} form={meshForm} asset={selectedAsset} mesh={mesh}
        runtime={runtime} operations={operations} connected={connection === 'connected'} busy={busy} runningOperation={isRunning ? job.operation : null}
        canSimplify={canSimplify} installingBackend={installingBackend}
        onChooseModel={() => {
          if (library.filters.kind !== 'mesh') library.applyFilters(EMPTY_ASSET_BROWSER_FILTERS);
          sidebar.showPanel('inventory');
        }}
        onSimplify={() => void simplify()} onRun={(operation, parameters) => void runMeshOperation(operation, parameters)}
        onInstallBackend={() => void installQuadriflowBackend()} openSettings={openSettings} />}
    </>;
  }

  const toolRail = <div role="group" aria-label="Model tools" data-slot="model-tools" className="h-full overflow-y-auto">
    <SidebarMenu className="p-1.5">
      {([
        { key: 'generation', label: 'New model', icon: ImageSquareIcon },
        { key: 'optimize', label: 'Optimize', icon: SlidersHorizontalIcon },
        ...meshOperationOptions.map(tool => ({ key: tool.id, label: tool.label ?? tool.title, icon: tool.icon })),
      ] as const).map(({ key, label, icon: Icon }) => (
        <SidebarMenuItem key={key}>
          <SidebarMenuButton type="button" isActive={openInspector === key} aria-label={label}
            tooltip={{ children: label, hidden: false, sideOffset: 8 }}
            className="size-9 justify-center p-0 data-active:text-primary [&_svg]:size-5"
            aria-current={openInspector === key ? true : undefined} aria-controls="workbench-inspector"
            onClick={() => setInspector(key)}>
            <Icon aria-hidden="true" />
          </SidebarMenuButton>
        </SidebarMenuItem>
      ))}
    </SidebarMenu>
  </div>;
  const showGenerateAction = canGenerate;
  const inspectorContent = <>
    <ScrollArea key={openInspector} type="auto" className="min-h-0 min-w-0 flex-1"
      viewportProps={{ tabIndex: 0, role: 'region', 'aria-label': `${inspectorTitle} content`, className: 'overscroll-contain [&>div]:block!' }}>
      {inspectorBody()}
    </ScrollArea>
    {openInspector === 'generation' && (showGenerateAction || generationResult?.result?.asset_id) && <SidebarFooter className="shrink-0 border-t px-4 py-3">
      {showGenerateAction && <ActionButton disabled={!form.request || busy || form.justSubmitted || connection !== 'connected'}
        onClick={() => void generate()}>Generate 3D</ActionButton>}
      {generationResult?.result?.asset_id && <Button variant="secondary" disabled={busy || isRunning} onClick={() => void openRecentJob(generationResult.id)}>View generated model</Button>}
    </SidebarFooter>}
  </>;
  const toolInspector = (
    <aside className="flex h-full min-h-0 min-w-0 flex-col" id="workbench-inspector" data-tool={openInspector}
      aria-labelledby="workbench-inspector-title">
      <SidebarHeader className="shrink-0 flex-row items-center gap-1 border-b px-4 py-2 font-heading text-sm font-medium">
        <h2 id="workbench-inspector-title" tabIndex={-1}>{inspectorTitle}</h2>
        {meshTool && <HelpTip label="About mesh tools">Tools create a new asset and never overwrite the original GLB.</HelpTip>}
      </SidebarHeader>
      {inspectorContent}
    </aside>
  );

  const toaster = <Toaster theme={theme} closeButton visibleToasts={3} containerAriaLabel="Notifications"
        offset={{ right: 12, bottom: sidebar.narrow ? 80 : 12 }}
        mobileOffset={{ left: 12, right: 12, bottom: 80 }} />;
  if (connection === 'signed-out') {
    return <EngineConnections value={connections}>
      {toaster}
      <SignIn api={api} expired={tokenExpired} onSignedIn={() => void connect()} />
    </EngineConnections>;
  }

  return (
    <EngineConnections value={connections}>
      {toaster}
      <SettingsPage api={api} section={settingsSection} backendId={settingsBackend} runtime={runtime} runtimeFailed={runtimeStatus.failed}
        connection={connection} busy={busy || isRunning || installingBackend}
        jobs={recentJobs} operationLabel={studioOperationLabel} onJobDetails={showJobDetails}
        theme={theme} onThemeChange={setTheme}
        onVisit={openSettings} onClose={closeSettings}
        onOpenJobs={() => openJobs()} onActivityChange={setSettingsActivity}
        onReconnect={() => void connect({ announce: true })} onForgetToken={authRequired ? forgetToken : null} onRefreshJobs={refreshRecentJobs} onRuntimeChange={runtimeStatus.update}
        onRuntimeAction={runRuntimeAction} onSetupEnvironment={() => void startRuntimeAction(() => api.setupModelEnvironment())} />
      <div className={`${settingsSection ? 'hidden' : 'flex'} h-dvh min-w-0 flex-col overflow-hidden bg-background`} onDragOver={(event) => {
      if (!event.dataTransfer.types.includes('Files')) return;
      event.preventDefault();
      setDragging(true);
    }} onDragLeave={(event) => {
      if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false);
    }} onDrop={(event) => {
      if (!event.dataTransfer.types.includes('Files')) return;
      event.preventDefault();
      setDragging(false);
      void importFiles(event.dataTransfer.files);
    }}>
      <header className="z-10 flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b bg-background px-4 py-2">
        <span className="font-heading text-sm font-medium">meshharbor</span>
        {engineAway && <div className="flex items-center gap-2 text-xs" data-slot="engine-offline">
          <WarningCircleIcon className="size-4 text-destructive" aria-hidden="true" />
          <span>Engine offline</span>
          <Button variant="outline" size="sm" aria-disabled={connection === 'connecting'}
            onClick={() => { if (connection !== 'connecting') void connect({ announce: true }); }}>
            {connection === 'connecting' ? 'Reconnecting…' : 'Reconnect'}
          </Button>
        </div>}
        <div className="ml-auto flex flex-wrap items-center gap-1 sm:gap-2">
          <Button variant={sidebar.open && sidebar.panel === 'inventory' ? 'secondary' : 'ghost'} size="sm" ref={sidebar.inventoryTriggerRef}
            aria-expanded={sidebar.open && sidebar.panel === 'inventory'} aria-haspopup={sidebar.narrow ? 'dialog' : undefined}
            aria-controls={sidebar.open && sidebar.panel === 'inventory' ? (sidebar.narrow ? 'workbench-sidebar-drawer' : 'workbench-sidebar-dock') : undefined}
            onClick={() => sidebar.togglePanel('inventory')}><SquaresFourIcon aria-hidden="true" /> Inventory</Button>
          <Button variant={sidebar.open && sidebar.panel === 'jobs' ? 'secondary' : 'ghost'} size="sm" ref={sidebar.jobsTriggerRef}
            aria-expanded={sidebar.open && sidebar.panel === 'jobs'} aria-haspopup={sidebar.narrow ? 'dialog' : undefined}
            aria-controls={sidebar.open && sidebar.panel === 'jobs' ? (sidebar.narrow ? 'workbench-sidebar-drawer' : 'workbench-sidebar-dock') : undefined}
            onClick={() => { setFocusedJobId(null); sidebar.togglePanel('jobs'); }}><ListChecksIcon aria-hidden="true" /> Jobs</Button>
          <Button variant="ghost" size="sm" ref={settingsTrigger} onClick={() => openSettings('models')}><GearSixIcon data-icon="inline-start" aria-hidden="true" /> Settings</Button>
          {!settingsSection && <NotificationHistory />}
        </div>
      </header>

      <main className="relative flex min-h-0 min-w-0 flex-1 flex-col" data-connection={connection}>
          <h1 className="sr-only">MeshHarbor Studio</h1>
          <input ref={fileInputRef} className="sr-only" aria-label="Choose 3D model files" tabIndex={-1} type="file" multiple accept=".glb,.fbx,.obj,.stl,.zip,model/gltf-binary" onChange={(event) => { if (event.currentTarget.files) void importFiles(event.currentTarget.files); event.currentTarget.value = ''; }} />
          <input ref={inventoryInputRef} className="sr-only" aria-label="Choose image files" tabIndex={-1} type="file" multiple accept=".png,.jpg,.jpeg,image/png,image/jpeg" onChange={(event) => { if (event.currentTarget.files) void importFiles(event.currentTarget.files); event.currentTarget.value = ''; }} />
            <WorkbenchLayout state={settingsSection && sidebar.narrow ? { ...sidebar, open: false } : sidebar} inspector={toolInspector} tools={toolRail}
              content={sidebar.panel === 'jobs' ?
                <JobsPanel api={api} events={events} jobs={historyJobs} historyPage={historyPage} localActivities={localActivities} focusedJobId={focusedJobId} selectedGeneration={selectedPendingJob}
                  connection={connection} loaded={jobFeedLoaded} unavailable={jobFeedFailed} resultBlocked={isRunning} retryBlocked={busy || isRunning}
                  operationLabel={studioOperationLabel} onRefresh={refreshJobHistory} onReconnect={() => void connect({ announce: true })}
                  onStop={requestStop} onDetails={showJobDetails}
                  onRetry={(target, trigger) => { retryTrigger.current = trigger; setRetryTarget(target); }}
                  onLoadOlder={before => api.jobs(JOB_PAGE_SIZE, { before })}
                  onViewResult={id => { if (sidebar.narrow) sidebar.setOpen(false); void openRecentJob(id); }} /> :
              <Tabs value={library.filters.kind} onValueChange={kind => {
                if (kind === 'mesh' || kind === 'image') library.applyFilters({ ...EMPTY_ASSET_BROWSER_FILTERS, kind });
              }} className="@container min-w-0 text-xs" id="asset-library">
                <TabsList aria-label="Asset types" className="mx-3 mt-2 grid w-auto grid-cols-2">
                  <TabsTrigger value="mesh">3D models</TabsTrigger>
                  <TabsTrigger value="image">Images</TabsTrigger>
                </TabsList>
                <TabsContent value={library.filters.kind} className="focus-visible:outline-ring">
                <div className="grid min-w-0 gap-2 border-b px-3 py-3">
                  <div className="flex min-w-0 items-center gap-2">
                    <Button variant="outline" size="sm" className="min-w-0 flex-1 justify-center" disabled={busy || connection !== 'connected'}
                      onClick={() => (library.filters.kind === 'mesh' ? fileInputRef : inventoryInputRef).current?.click()}>
                      {library.filters.kind === 'mesh' ? <><CubeIcon aria-hidden="true" /> Open model</> : <><PlusIcon aria-hidden="true" /> Import images</>}
                    </Button>
                    <LibraryManager api={api} selected={selectedAsset?.kind === library.filters.kind ? selectedAsset : null}
                      disabled={busy || isRunning || connection !== 'connected'} onChange={updateLibrary} onEmptied={forgetTrash} />
                    <Button variant="ghost" size="icon-sm" aria-label="Refresh assets" title="Refresh assets"
                      onClick={() => void library.refresh()} disabled={connection !== 'connected'}><ArrowsClockwiseIcon aria-hidden="true" /></Button>
                  </div>
                {showLibraryFilters && <InventorySearch filters={library.filters} active={hasActiveAssetFilters}
                  disabled={connection !== 'connected'} query={library.searchInput} onApply={library.applyFilters}
                  onSearchInput={library.changeSearch} />}
                <Disclosure className="min-w-0 text-muted-foreground" title="Find by ID">
                  <form className="mt-2 grid gap-2" onSubmit={event => { event.preventDefault(); void openStoredAsset(storedItemId.trim()); }}>
                    <Field>
                      <FieldLabel htmlFor="stored-item-id">Asset or artifact ID</FieldLabel>
                      <Input id="stored-item-id" value={storedItemId} onChange={event => setStoredItemId(event.currentTarget.value)} />
                    </Field>
                    <div className="flex flex-wrap gap-1">
                      <Button type="submit" variant="outline" size="sm" disabled={!storedItemId.trim() || busy || connection !== 'connected'}>Open asset</Button>
                      <Button type="button" variant="outline" size="sm" disabled={!storedItemId.trim() || downloading || connection !== 'connected'}
                        onClick={() => void downloadStoredArtifact(storedItemId.trim())}>Download artifact</Button>
                    </div>
                  </form>
                </Disclosure>
                </div>
                <div className="grid min-w-0 gap-3 px-3 py-3">
                {library.filters.kind === 'mesh' && <PendingGenerationCards jobs={visiblePendingGenerationJobs} sources={referenceNames}
                  selectedId={selectedPendingJob?.id ?? null} onSelect={pending => selectPendingModel(pending)} />}
                {matchingAssets.length > 0 && <p className="text-xs text-muted-foreground" aria-live="polite">
                  {library.loading ? 'Loading assets…' : `${matchingAssets.length} loaded ${hasActiveAssetFilters ? 'result' : 'asset'}${matchingAssets.length === 1 ? '' : 's'}`}
                </p>}
                {matchingAssets.length === 0
                  ? (library.filters.kind !== 'mesh' || !visiblePendingGenerationJobs.length) && <Empty role="status"><EmptyHeader><EmptyDescription>
                      {library.loading ? 'Loading assets…' : hasActiveAssetFilters
                        ? 'No matching assets' : library.filters.kind === 'mesh' ? 'Opened GLBs and 3D results appear here' : 'Imported images appear here'}
                    </EmptyDescription></EmptyHeader></Empty>
                  : <div className={ASSET_GALLERY_GRID}>{matchingAssets.map(renderAssetCard)}</div>}
                {pinnedAssets.length > 0 && <section className="grid grid-cols-1 gap-2 border-t pt-3" aria-label="Current selection and comparison">
                  <h3 className="text-xs text-muted-foreground">Current selection</h3>
                  <div className={ASSET_GALLERY_GRID}>{pinnedAssets.map(renderAssetCard)}</div>
                </section>}
                {library.nextCursor && (
                  <div className="flex justify-center">
                    <Button type="button" variant="outline" size="sm" onClick={() => void library.refresh(true)} disabled={library.loading || connection !== 'connected'}>
                      {library.loading ? 'Loading…' : 'Load more assets'}
                    </Button>
                  </div>
                )}
                </div>
                </TabsContent>
              </Tabs>
              }
            >

            <section className="@container flex min-h-0 min-w-0 flex-1 flex-col bg-muted dark:bg-neutral-800" aria-label={selectedPendingJob ? 'Pending model preview' : selectedAsset ? 'Selected asset' : 'Start a model'}>
              {selectedPendingJob ? <Empty className="m-auto min-h-0 w-full overflow-auto">
                <EmptyHeader>
                  <EmptyMedia variant="icon"><CubeIcon aria-hidden="true" /></EmptyMedia>
                  <EmptyTitle className="wrap-anywhere">{generationJobName(selectedPendingJob, referenceNames)}</EmptyTitle>
                  <EmptyDescription role="status">{jobStage(selectedPendingJob)}</EmptyDescription>
                </EmptyHeader>
                <EmptyContent><Button variant="outline" onClick={() => openJobs(selectedPendingJob.id)}>View in Jobs</Button></EmptyContent>
              </Empty> : !selectedAsset ? <div className="flex min-h-0 flex-1 overflow-y-auto">
                <div className="m-auto grid w-full max-w-4xl items-center gap-4 p-4 @min-[42rem]:grid-cols-[minmax(0,22rem)_minmax(0,24rem)] @min-[42rem]:gap-8 sm:p-6">
                <div className="order-2 grid min-w-0 gap-4 @min-[42rem]:order-first">
                  <h2 className="font-heading text-xl font-medium @min-[42rem]:text-3xl">Start with a model or an image</h2>
                  <div className="flex flex-wrap gap-2">
                    <Button onClick={() => {
                      if (library.filters.kind !== 'mesh') library.applyFilters(EMPTY_ASSET_BROWSER_FILTERS);
                      sidebar.showPanel('inventory');
                    }}><CubeIcon data-icon="inline-start" aria-hidden="true" /> Browse inventory</Button>
                    <Button variant="outline" onClick={() => setInspector('generation')}><ImageSquareIcon data-icon="inline-start" aria-hidden="true" /> Create from image</Button>
                  </div>
                  <p className="text-xs text-muted-foreground">Drop a GLB, FBX, OBJ, STL, PNG or JPEG here</p>
                </div>
                <MeshStudy />
                </div>
              </div> : <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                <div className="flex shrink-0 flex-wrap items-center gap-2 border-b bg-card p-2 text-card-foreground">
                <div className="flex min-w-0 flex-1 items-center justify-between gap-2 max-sm:basis-full">
                  <div className="flex min-w-0 items-center gap-2 text-xs">{selectedAsset.kind === 'image' ? <FileImageIcon aria-hidden="true" /> : <CubeIcon aria-hidden="true" />} <span className="truncate font-medium" title={selectedAsset.name}>{selectedAsset.model?.name ?? selectedAsset.name}</span></div>
                  {selectedComparisonPair && (
                    <Tabs className="shrink-0" activationMode="manual"
                      value={activeView} onValueChange={value => {
                        if ((value === 'source' || value === 'result') && value !== activeView) void selectComparisonSide(value);
                      }}>
                      <TabsList aria-label="Preview version" aria-busy={comparisonLoadingSide !== null}>
                        {(['source', 'result'] as const).map(side => <TabsTrigger key={side} id={`preview-tab-${side}`} value={side}
                          aria-controls="preview-asset" disabled={comparisonLoadingSide !== null || busy || connection !== 'connected'}>
                          {side === 'source' ? 'Original' : 'Result'}
                        </TabsTrigger>)}
                      </TabsList>
                    </Tabs>
                  )}
                </div>
                {selectedAsset.kind === 'image' && <Button variant="secondary" size="sm" disabled={busy || isRunning} onClick={() => {
                  form.useAsReference(selectedAsset);
                  setInspector('generation');
                }}><ImageSquareIcon data-icon="inline-start" aria-hidden="true" /> Use as reference</Button>}
                </div>
                {selectedAsset.trashed && <p role="status" className="shrink-0 border-b bg-muted px-3 py-2 text-xs">
                  This model is in Trash. You can preview or export it. Restore it in Inventory → Manage library to edit it.
                </p>}
                <div id="preview-asset" role={selectedComparisonPair ? 'tabpanel' : undefined}
                  aria-labelledby={selectedComparisonPair ? `preview-tab-${activeView}` : undefined}
                  tabIndex={selectedComparisonPair ? 0 : undefined}
                  className="flex min-h-0 flex-1 flex-col">
                  <PreviewSurface asset={previewAsset} comparison={previewComparison} loadModel={loadPreview} onError={reportPreviewError} theme={theme} />
                </div>
                {showVersionStats && <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-t bg-card px-3 py-2 text-xs tabular-nums text-muted-foreground [&_strong]:font-medium [&_strong]:text-foreground" role="group" aria-label="Original to result comparison">
                  {typeof beforeTriangles === 'number' && typeof afterTriangles === 'number' && <span>Triangles <strong>{beforeTriangles.toLocaleString()} → {afterTriangles.toLocaleString()}</strong></span>}
                  {comparisonSizes && <span>GLB size <strong>{comparisonSizes}</strong></span>}
                </div>}
                {selectedAsset && (
                  <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-t bg-card px-3 py-2 text-xs tabular-nums">
                    <div className="flex items-center gap-2 text-muted-foreground"><Badge variant="outline">{isFbx ? 'FBX' : selectedAsset.kind === 'mesh' ? 'GLB' : selectedAsset.mime_type === 'image/png' ? 'PNG' : 'JPG'}</Badge><div><span>{formatSize(selectedAsset.byte_size)}{!isFbx && ` · ${selectedAsset.kind === 'mesh' ? `${Number(selectedAsset.metadata.mesh_count ?? 0)} mesh${Number(selectedAsset.metadata.mesh_count ?? 0) === 1 ? '' : 'es'}` : 'Reference image'}`}</span></div></div>
                    <Separator orientation="vertical" className="ml-auto hidden h-4 sm:block" />
                    {mesh.isMesh && <><div className="grid gap-1 [&>span]:text-muted-foreground [&>strong]:font-medium"><span>Triangles</span><strong>{Number(selectedAsset.metadata.triangles ?? 0).toLocaleString()}</strong></div><div className="grid gap-1 [&>span]:text-muted-foreground [&>strong]:font-medium"><span>Materials</span><strong>{Number(selectedAsset.metadata.material_count ?? 0)}</strong></div></>}
                    {selectedAsset.kind === 'image' && <div className="grid gap-1 [&>span]:text-muted-foreground [&>strong]:font-medium"><span>Input</span><strong>{selectedAsset.mime_type === 'image/png' ? 'PNG' : 'JPEG'}</strong></div>}
                    <div className="grid gap-1 [&>span]:text-muted-foreground [&>strong]:font-medium">
                      <span>{selectedAsset.model_version ? `Version ${selectedAsset.model_version}` : 'Version'}</span><strong>{selectedAsset.model
                        ? selectedAsset.id === selectedAsset.model.current_asset_id ? 'Current' : 'Historical'
                        : selectedAsset.source_asset_id ? 'Result' : 'Original'}</strong>
                    </div>
                  </div>
                )}
              {reportCard && <OperationReport report={reportCard} />}
                {selectedAsset.kind === 'mesh' && <div className="flex shrink-0 flex-wrap justify-end gap-2 border-t bg-card px-3 py-2" role="group" aria-label="File actions">
                  {selectedAsset.model && <div className="mr-auto">
                    <ModelVersionHistory key={selectedAsset.model.id} api={api} model={selectedAsset.model} viewingId={selectedAsset.id} readOnly={Boolean(selectedAsset.trashed)}
                      disabled={connection !== 'connected' || busy || comparisonLoadingSide !== null}
                      operationLabel={studioOperationLabel} onView={showModelVersion} />
                  </div>}
                  {quadArtifact && <Button variant="secondary" size="sm" title="Editable quad topology without textures or UVs" disabled={downloading || comparisonLoadingSide !== null || connection !== 'connected'} onClick={() => void downloadResult(quadArtifact)}>Quad OBJ</Button>}
                  <DetailLevels asset={selectedAsset} disabled={downloading || comparisonLoadingSide !== null || connection !== 'connected'} onDownload={artifact => void downloadResult(artifact)} />
                  {mesh.isMesh && <BlenderExport api={api} asset={selectedAsset} disabled={comparisonLoadingSide !== null || connection !== 'connected'} />}
                  <AssetFormatExport key={selectedAsset.id} original={isFbx ? 'fbx' : 'glb'} disabled={downloading || comparisonLoadingSide !== null || connection !== 'connected'} onExport={format => void convertAsset(format)} />
                  <Button variant={exportIsPrimary && !cloudExport ? 'default' : 'secondary'} size="sm" data-review-action={exportIsPrimary && !cloudExport || undefined} aria-label={`Export selected ${isFbx ? 'FBX' : 'GLB'}`} disabled={downloading || comparisonLoadingSide !== null || connection !== 'connected'} onClick={() => void downloadResult()}><DownloadSimpleIcon aria-hidden="true" /> Export {isFbx ? 'FBX' : 'GLB'}</Button>
                  {cloudExport && <Button variant={exportIsPrimary ? 'default' : 'secondary'} size="sm" data-review-action={exportIsPrimary || undefined} disabled={downloading || comparisonLoadingSide !== null || connection !== 'connected'} onClick={() => void downloadResult(cloudExport)}><DownloadSimpleIcon aria-hidden="true" /> Export {cloudExportLabel}{cloudExport.mime_type === 'application/zip' && ' (ZIP)'}</Button>}
                </div>}
                {selectedAsset.kind === 'image' && <div className="flex shrink-0 justify-end border-t bg-card px-3 py-2">
                  <Button variant="secondary" size="sm" disabled={downloading || connection !== 'connected'} onClick={() => void downloadResult()}>
                    <DownloadSimpleIcon aria-hidden="true" /> Export image
                  </Button>
                </div>}
              </div>}

            </section>

            </WorkbenchLayout>
      </main>
      {dragging && <div className="pointer-events-none fixed inset-0 z-30 grid place-items-center bg-background/80 p-4">
        <Empty className="w-fit border bg-card">
          <EmptyHeader>
            <EmptyMedia variant="icon"><ArrowDownIcon className="text-primary" aria-hidden="true" /></EmptyMedia>
            <EmptyTitle>Drop a 3D model or source image here</EmptyTitle>
            <EmptyDescription>Import starts locally on your computer</EmptyDescription>
          </EmptyHeader>
        </Empty>
      </div>}

      </div>
      {currentDetails && <JobDetails key={currentDetails.id} api={api} events={events} job={currentDetails} title={studioOperationLabel(currentDetails.operation)}
        onClose={() => setDetailsTarget(null)} returnFocus={() => {
          const trigger = detailsTrigger.current;
          if (trigger?.isConnected && trigger.getClientRects().length) trigger.focus();
          else focusPanelHeading();
        }} />}
      <StopJobDialog target={stopTarget} stopping={stoppingJob} trigger={stopTrigger} focusFallback={focusPanelHeading}
        onClose={() => setStopTarget(null)} onConfirm={() => void stopJob()} />
      <RetryJobDialog target={retryTarget} busy={busy} disabled={isRunning || connection !== 'connected'} trigger={retryTrigger}
        focusFallback={focusPanelHeading} onClose={() => setRetryTarget(null)} onConfirm={() => void retryJob()} />
    </EngineConnections>
  );
}
