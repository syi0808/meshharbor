import { useRef, useState } from 'react';
import { cancelJobNotice, type MeshHarborApi } from './api';
import type { EngineEvents } from './engine-events';
import { RetryJobDialog, StopJobDialog } from './JobActionDialogs';
import { JobDetails } from './JobDetails';
import { studioOperationLabel } from './mesh-tools';
import { notify } from './notify';
import type { Job } from './types';

/** The dialogs that a job's Details, Stop and Retry buttons open. Render `dialogs` once. */
export function useJobDialogs({ api, events, recentJobs, busy, blocked, focusFallback, onStopped, onRetry }: {
  api: MeshHarborApi;
  events: EngineEvents;
  recentJobs: Job[];
  busy: boolean;
  /** Whether the engine cannot take a retry now. */
  blocked: boolean;
  focusFallback: () => void;
  onStopped: (job: Job) => void;
  onRetry: (job: Job) => Promise<boolean>;
}) {
  const [detailsTarget, setDetailsTarget] = useState<Job | null>(null);
  const detailsTrigger = useRef<HTMLButtonElement | null>(null);
  const [stopTarget, setStopTarget] = useState<Job | null>(null);
  const [stopping, setStopping] = useState(false);
  const stopTrigger = useRef<HTMLButtonElement | null>(null);
  const [retryTarget, setRetryTarget] = useState<Job | null>(null);
  const retryTrigger = useRef<HTMLButtonElement | null>(null);
  const details = detailsTarget ? recentJobs.find(saved => saved.id === detailsTarget.id) ?? detailsTarget : null;

  async function stop() {
    if (!stopTarget || stopping) return;
    setStopping(true);
    try {
      const queuedOnly = stopTarget.state === 'queued';
      const updated = await api.cancelJob(stopTarget.id, queuedOnly);
      onStopped(updated);
      const alreadyStarted = queuedOnly && updated.state !== 'queued' && updated.state !== 'cancelled';
      notify(updated.state === 'cancelled' ? 'success' : !alreadyStarted && updated.state === 'cancelling' ? 'info' : 'warning',
        alreadyStarted ? 'The job already started and was not removed.' : cancelJobNotice(updated), stopTarget.input_asset_name ?? undefined);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not stop this job.');
    } finally {
      setStopping(false);
      setStopTarget(null);
    }
  }

  async function retry() {
    if (retryTarget && await onRetry(retryTarget)) setRetryTarget(null);
  }

  return {
    showDetails(job: Job, trigger: HTMLButtonElement) {
      detailsTrigger.current = trigger;
      setDetailsTarget(job);
    },
    requestStop(job: Job, trigger: HTMLButtonElement) {
      stopTrigger.current = trigger;
      setStopTarget(job);
    },
    requestRetry(job: Job, trigger: HTMLButtonElement) {
      retryTrigger.current = trigger;
      setRetryTarget(job);
    },
    dialogs: <>
      {details && <JobDetails key={details.id} api={api} events={events} job={details} title={studioOperationLabel(details.operation)}
        onClose={() => setDetailsTarget(null)} returnFocus={() => {
          const trigger = detailsTrigger.current;
          if (trigger?.isConnected && trigger.getClientRects().length) trigger.focus();
          else focusFallback();
        }} />}
      <StopJobDialog target={stopTarget} stopping={stopping} trigger={stopTrigger} focusFallback={focusFallback}
        onClose={() => setStopTarget(null)} onConfirm={() => void stop()} />
      <RetryJobDialog target={retryTarget} busy={busy} disabled={blocked} trigger={retryTrigger}
        focusFallback={focusFallback} onClose={() => setRetryTarget(null)} onConfirm={() => void retry()} />
    </>,
  };
}
