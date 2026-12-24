import { useEffect, useRef, useState } from 'react';
import { ApiResponseError, engineProblem, isActiveJob, type MeshHarborApi } from './api';
import { notify } from './notify';
import type { Asset, Job } from './types';

const POLL_MS = 400;

/**
 * Cuts the object out of a reference image, which stays in the library, and passes the new image on.
 * `onJob` gets the job when it starts and ends. The job feed announces how it went.
 */
export function useBackgroundRemoval(api: MeshHarborApi, onJob: (job: Job) => void, onDone: (original: Asset, cutOut: Asset) => void) {
  const [imageId, setImageId] = useState<string | null>(null);
  const stop = useRef<AbortController | null>(null);
  useEffect(() => () => stop.current?.abort(), []);

  async function remove(image: Asset) {
    if (stop.current) return;
    const controller = stop.current = new AbortController();
    setImageId(image.id);
    try {
      const started = await api.createMatteJob(image.id);
      onJob(started);
      const job = await finished(api, started, controller.signal);
      onJob(job);
      if (job.state !== 'succeeded') return;
      const cutOutId = job.result!.asset_id!;
      if (cutOutId === image.id) {
        notify('info', 'The background of this image is already transparent.');
        return;
      }
      const cutOut = await api.derivedAsset(cutOutId, controller.signal);
      if (!controller.signal.aborted) onDone(image, cutOut);
    } catch (cause) {
      if (!controller.signal.aborted) {
        notify('error', 'Could not remove the background.', engineProblem(cause, 'The engine did not answer.'));
      }
    } finally {
      stop.current = null;
      if (!controller.signal.aborted) setImageId(null);
    }
  }

  return { imageId, remove };
}

export type BackgroundRemoval = ReturnType<typeof useBackgroundRemoval>;

/** Follows a job to its end. A read that fails on the way there is tried again. */
async function finished(api: MeshHarborApi, job: Job, signal: AbortSignal): Promise<Job> {
  while (isActiveJob(job)) {
    await new Promise(resolve => window.setTimeout(resolve, POLL_MS));
    signal.throwIfAborted();
    try {
      job = await api.job(job.id);
    } catch (cause) {
      if (cause instanceof ApiResponseError) throw cause;
    }
  }
  return job;
}
