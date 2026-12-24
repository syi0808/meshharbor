import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import { cancelJobNotice, generationLabel, isActiveJob, isGenerationOperation, isMissingResponse, LatestRequestGuard, savedJobAssetId, type MeshHarborApi } from './api';
import type { AssetBrowserFilters } from './inventory';
import { JOB_PAGE_SIZE, mergeJobRecords } from './job-activity';
import { notify } from './notify';
import type { Asset, Job } from './types';

type JobFeedOptions = {
  api: MeshHarborApi;
  connected: boolean;
  job: Job | null;
  jobRef: RefObject<Job | null>;
  assetFiltersRef: RefObject<AssetBrowserFilters>;
  onAsset: (asset: Asset) => void;
  /** Decides whether a failed poll means the engine is gone, and reports that itself. */
  onFailure: () => Promise<boolean>;
  operationLabel: (operation: string) => string;
};

export function useJobFeed({ api, connected, job, jobRef, assetFiltersRef, onAsset, onFailure, operationLabel }: JobFeedOptions) {
  const [jobSnapshot, setJobSnapshot] = useState<Job[]>([]);
  const [historyPage, setHistoryPage] = useState<Job[]>([]);
  const observedJobStates = useRef(new Map<string, Job['state']>());
  const localGenerations = useRef(new Set<string>());
  const [jobFeedLoaded, setJobFeedLoaded] = useState(false);
  const [jobFeedFailed, setJobFeedFailed] = useState(false);
  const firstPage = useRef(true);
  const jobFeedInFlight = useRef<Promise<boolean> | null>(null);
  const observedJobResults = useRef(new Set<string>());
  const [pendingSelection, setPendingSelection] = useState<Job | null>(null);
  const pendingSelectionRef = useRef<Job | null>(null);
  const [generationResult, setGenerationResult] = useState<Job | null>(null);
  const recentJobsRequestGuard = useRef(new LatestRequestGuard());

  const recentJobs = useMemo(() => mergeJobRecords(jobSnapshot, job ? [job] : []), [job, jobSnapshot]);
  const localGenerationActive = recentJobs.some(saved => isActiveJob(saved) && !saved.parameters?.provider
    && localGenerations.current.has(saved.id));
  const markJobResult = useCallback((id: string) => { observedJobResults.current.add(id); }, []);

  // Individually fetched completions must reach the preview and notifications,
  // but must not advance the cursor past unseen history.
  const historyJobs = useMemo(() => {
    const active = recentJobs.filter(isActiveJob);
    const completed = recentJobs.filter(saved => !isActiveJob(saved));
    return [...active, ...completed.slice(0, JOB_PAGE_SIZE)];
  }, [recentJobs]);
  const selectedPendingJob = useMemo(() => {
    if (!pendingSelection) return null;
    const latest = recentJobs.find(saved => saved.id === pendingSelection.id);
    return latest ? mergeJobRecords([latest], [pendingSelection])[0] : pendingSelection;
  }, [recentJobs, pendingSelection]);

  const selectPending = useCallback((next: Job | null) => {
    pendingSelectionRef.current = next;
    setPendingSelection(next);
  }, []);

  // Keep the final record even after the next history refresh drops it. In
  // particular a stopped or failed selection has no model to replace it.
  useEffect(() => {
    if (selectedPendingJob && !isActiveJob(selectedPendingJob)
      && isActiveJob(pendingSelectionRef.current)
      && pendingSelectionRef.current.id === selectedPendingJob.id) selectPending(selectedPendingJob);
  }, [selectedPendingJob, selectPending]);

  const rememberJob = useCallback((next: Job) => {
    setJobSnapshot(current => mergeJobRecords([next], current));
  }, []);

  function trackGeneration(next: Job) {
    if (isActiveJob(next)) localGenerations.current.add(next.id);
    if (!observedJobStates.current.has(next.id)) observedJobStates.current.set(next.id, next.state);
    if (next.state === 'succeeded' && next.result?.asset_id) setGenerationResult(next);
    rememberJob(next);
  }

  function recordStop(updated: Job) {
    if (updated.state === 'cancelled') {
      localGenerations.current.delete(updated.id);
      observedJobStates.current.set(updated.id, updated.state);
    }
    rememberJob(updated);
  }

  const invalidateFeed = useCallback(() => {
    recentJobsRequestGuard.current.invalidate();
    jobFeedInFlight.current = null;
  }, []);

  useEffect(() => {
    const observed = new Map<string, Job['state']>();
    let newestGenerationResult: Job | undefined;
    for (const saved of recentJobs) {
      const prior = observedJobStates.current.get(saved.id);
      observed.set(saved.id, saved.state);
      if (!prior || prior === saved.state || saved.id === jobRef.current?.id) continue;
      const operation = saved.parameters?.recovery_of ? 'Cloud download' : isGenerationOperation(saved.operation) ? generationLabel(saved.parameters?.input_mode) : operationLabel(saved.operation);
      const input = saved.input_asset_name ?? undefined;
      if (saved.state === 'running' && prior === 'queued') notify('info', `${operation} started.`, input);
      if (saved.state === 'succeeded') {
        if (saved.result?.export_warning) notify('warning', 'Model saved without the extra format.', saved.result.export_warning);
        else notify('success', `${operation} complete.`, input);
        if (localGenerations.current.delete(saved.id) && saved.result?.asset_id) newestGenerationResult ??= saved;
      } else if (saved.state === 'failed') {
        localGenerations.current.delete(saved.id);
        notify('error', `${operation} failed.`, saved.error?.message ?? input);
      } else if (saved.state === 'cancelled') {
        localGenerations.current.delete(saved.id);
        notify('info', cancelJobNotice(saved), input);
      }
    }
    if (newestGenerationResult) setGenerationResult(newestGenerationResult);
    observedJobStates.current = observed;
  }, [jobRef, operationLabel, recentJobs]);

  const refreshRecentJobs = useCallback((): Promise<boolean> => {
    if (jobFeedInFlight.current) return jobFeedInFlight.current;
    const requestId = recentJobsRequestGuard.current.begin();
    const request = api.jobs(JOB_PAGE_SIZE, { includeActive: true }).then(async jobs => {
      const page = jobs.filter(saved => !isActiveJob(saved));
      const known = new Set(jobs.map(saved => saved.id));
      const tracked = new Set(localGenerations.current);
      if (isActiveJob(pendingSelectionRef.current)) tracked.add(pendingSelectionRef.current.id);
      const missing = [...tracked].filter(id => !known.has(id));
      if (missing.length > 0) {
        const gone: string[] = [];
        const fetched = await Promise.all(missing.map(id => api.job(id).catch(cause => {
          if (isMissingResponse(cause)) gone.push(id);
          return null;
        })));
        jobs = [...jobs, ...fetched.filter((saved): saved is Job => saved !== null)];
        if (!recentJobsRequestGuard.current.isCurrent(requestId)) return false;
        // Stop following a generation the engine no longer has. Otherwise its
        // card stays in progress and blocks tools that wait for it.
        for (const id of gone) {
          tracked.delete(id);
          localGenerations.current.delete(id);
          if (pendingSelectionRef.current?.id === id) selectPending(null);
        }
        if (gone.length > 0) notify('warning', gone.length === 1 ? 'A generation is no longer on the engine.' : 'Some generations are no longer on the engine.');
      }
      if (!recentJobsRequestGuard.current.isCurrent(requestId)) return false;
      // A delayed first page is a baseline, not a burst of new results.
      // Keep following submissions made while the feed was unavailable.
      if (firstPage.current) {
        for (const saved of page) {
          if (savedJobAssetId(saved) && !tracked.has(saved.id)) observedJobResults.current.add(saved.id);
        }
        firstPage.current = false;
      }
      setHistoryPage(page);
      setJobSnapshot(current => {
        const retained = new Set(jobs.map(saved => saved.id));
        return mergeJobRecords(jobs, current.filter(saved => retained.has(saved.id) || tracked.has(saved.id)
          || localGenerations.current.has(saved.id) || saved.id === jobRef.current?.id));
      });
      setJobFeedLoaded(true);
      setJobFeedFailed(false);
      for (const saved of jobs) {
        const assetId = savedJobAssetId(saved);
        if (!assetId || observedJobResults.current.has(saved.id)) continue;
        if (saved.id === jobRef.current?.id) {
          observedJobResults.current.add(saved.id);
          continue;
        }
        if (saved.id === pendingSelectionRef.current?.id || assetFiltersRef.current.kind !== 'mesh') continue;
        observedJobResults.current.add(saved.id);
        void api.jobResultAsset(assetId).then(onAsset).catch(() => {
          // Leave the saved record available in Jobs for manual recovery.
          // Do not restart failed reads on every feed refresh.
        });
      }
      return true;
    }).catch(cause => {
      if (!recentJobsRequestGuard.current.isCurrent(requestId)) return false;
      setJobFeedFailed(true);
      const message = cause instanceof Error ? `Could not refresh recent job records. ${cause.message}` : 'Could not refresh recent job records.';
      throw new Error(message);
    }).finally(() => {
      if (jobFeedInFlight.current === request) jobFeedInFlight.current = null;
    });
    jobFeedInFlight.current = request;
    return request;
  }, [api, assetFiltersRef, jobRef, onAsset, selectPending]);

  useEffect(() => {
    if (!connected) return;
    let timer: number;
    let stopped = false;
    let unavailable = false;
    const poll = async () => {
      window.clearTimeout(timer);
      if (document.visibilityState === 'visible') {
        try {
          if (await refreshRecentJobs()) unavailable = false;
        } catch (cause) {
          if (stopped || await onFailure()) return;
          if (!stopped && !unavailable) notify('error', cause instanceof Error ? cause.message : 'Could not refresh job history.');
          unavailable = true;
        }
      }
      if (!stopped) {
        window.clearTimeout(timer);
        timer = window.setTimeout(poll, 2000);
      }
    };
    const onVisibilityChange = () => { if (document.visibilityState === 'visible') void poll(); };
    void poll();
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [connected, onFailure, refreshRecentJobs]);

  return {
    recentJobs, historyJobs, historyPage, jobFeedLoaded, jobFeedFailed, selectedPendingJob, pendingSelectionRef, generationResult,
    localGenerationActive, markJobResult, selectPending, rememberJob, trackGeneration, recordStop,
    invalidateFeed, refreshRecentJobs,
  };
}
