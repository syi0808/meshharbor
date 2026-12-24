import { useCallback, useEffect, type RefObject } from 'react';
import { cancelJobNotice, isActiveJob, isMissingResponse, isUnauthorizedResponse, jobPollRetryDelay, type MeshHarborApi } from './api';
import { pollEngine, type EngineEvents } from './engine-events';
import { formatSize } from './inventory';
import { notify } from './notify';
import type { Job } from './types';

type TrackedJobOptions = {
  api: MeshHarborApi;
  events: EngineEvents;
  connected: boolean;
  job: Job | null;
  jobRef: RefObject<Job | null>;
  recentJobs: Job[];
  setJob: (next: Job | null) => void;
  setReportJob: (next: Job | null) => void;
  refreshRuntime: () => Promise<void>;
  refreshOperations: () => Promise<void>;
  operationLabel: (operation: string) => string;
};

// The detail endpoint is the low-latency path, not the sole authority.
// setJob advances jobRef synchronously, so only the first terminal update
// can notify, unlock tools and trigger the result-selection effect.
export function useTrackedJob({
  api, events, connected, job, jobRef, recentJobs, setJob, setReportJob, refreshRuntime, refreshOperations, operationLabel,
}: TrackedJobOptions) {
  const applyUpdate = useCallback((latest: Job) => {
    const current = jobRef.current;
    if (!isActiveJob(current) || current.id !== latest.id) return;
    if (isActiveJob(latest)) {
      if (current.state === 'cancelling' && latest.state !== 'cancelling') return;
      if (latest.state === 'running' && current.state === 'queued') {
        notify('info', `${operationLabel(latest.operation)} started.`);
      }
      setJob(latest);
      return;
    }
    setJob(latest);
    if (latest.operation.startsWith('runtime.')) {
      void refreshRuntime();
      void refreshOperations();
      if (latest.state === 'succeeded') setReportJob(null);
    }
    announceCompletion(latest, operationLabel);
  }, [jobRef, operationLabel, refreshOperations, refreshRuntime, setJob, setReportJob]);

  useEffect(() => {
    if (!isActiveJob(job)) return;
    const saved = recentJobs.find(record => record.id === job.id);
    if (saved && !isActiveJob(saved)) applyUpdate(saved);
  }, [applyUpdate, job, recentJobs]);

  const activeId = isActiveJob(job) ? job.id : null;
  useEffect(() => {
    if (!activeId || !connected) return;
    let stopped = false;
    let consecutiveFailures = 0;
    const current = () => !stopped && isActiveJob(jobRef.current) && jobRef.current.id === activeId;
    const polling = pollEngine(events, 700, async () => {
      if (!current()) return false;
      try {
        const latest = await api.job(activeId);
        if (!current()) return false;
        consecutiveFailures = 0;
        applyUpdate(latest);
      } catch (cause) {
        if (!current()) return false;
        if (isMissingResponse(cause)) {
          // The engine answered and has no such job, for example after a restart
          // on another data directory. Retrying would lock the workspace.
          setJob(null);
          notify('warning', 'This job is no longer on the engine.', 'Editing is available again. Check Inventory for a saved result.');
          return false;
        }
        // Studio is about to ask for a token. Signing in resumes this poll.
        if (isUnauthorizedResponse(cause)) return false;
        const delay = jobPollRetryDelay(++consecutiveFailures);
        if (consecutiveFailures === 1) {
          notify('warning', 'Job status unavailable. Retrying…', cause instanceof Error ? cause.message : undefined);
        }
        return delay;
      }
    });
    return () => {
      stopped = true;
      polling.stop();
    };
  }, [activeId, api, applyUpdate, connected, events, jobRef, setJob]);
}

function announceCompletion(latest: Job, operationLabel: (operation: string) => string) {
  if (latest.state === 'succeeded') {
    if (latest.operation.startsWith('runtime.')) {
      notify('success', latest.operation === 'runtime.models.install'
        ? (latest.parameters?.backend_id?.startsWith('geosam2-')
          ? 'GeoSAM2 is ready. Open Separate a part to use it.'
          : 'Model installed and ready for offline generation.')
        : latest.operation === 'runtime.environment.setup'
        ? 'Shared environment is ready. Sign in to Hugging Face in Connections to install models.'
        : latest.operation === 'runtime.pixal3d.setup'
        ? 'The isolated Python environment is ready. Connect Hugging Face in Settings before downloading model files.'
        : latest.operation === 'runtime.pixal3d.install_models'
          ? 'Pinned model files are ready. MeshHarbor completed the one-time NAF conversion in an isolated tool environment.'
          : latest.operation === 'runtime.pixal3d.cuda_setup'
            ? 'The isolated CUDA environment and GPU preflight are ready. Connect Hugging Face in Settings before downloading model files.'
            : latest.operation === 'runtime.pixal3d.cuda_install_multiview'
              ? 'Pixal3D multiview weights are ready.'
            : latest.operation === 'runtime.pixal3d.cuda_install_models'
              ? 'Pinned CUDA model files are ready. Generation can now run offline on this NVIDIA host.'
              : 'The NAF checkpoint is converted and the Pixal3D runtime is ready.');
      return;
    }
    const resultReport = latest.result?.report ?? {};
    if (latest.operation === 'mesh.cleanup') {
      const removed = Math.max(
        0,
        Number(resultReport.triangles_before ?? 0) - Number(resultReport.triangles_after ?? 0),
      );
      const simplified = Number(resultReport.simplified_triangles_removed ?? 0);
      notify('success', removed > 0
        ? `Cleanup complete. Removed ${removed.toLocaleString()} triangles (${simplified.toLocaleString()} by simplification).`
        : 'Cleanup complete. No removable triangles were found.');
    } else if (latest.operation === 'mesh.voxel_remesh') {
      notify('success', 'Voxel Remesh complete. The new version contains geometry only.');
    } else if (latest.operation === 'render.optimize') {
      const before = Number(resultReport.vertex_cache_misses_before ?? 0);
      const after = Number(resultReport.vertex_cache_misses_after ?? 0);
      notify('success', `Render optimization complete. Estimated vertex-cache misses: ${before.toLocaleString()} → ${after.toLocaleString()}.`);
    } else if (latest.operation === 'mesh.compress') {
      const saved = Number(resultReport.bytes_saved ?? 0);
      notify('success', `Compression complete. Saved ${formatSize(saved)}. The exported GLB requires KHR_meshopt_compression support.`);
    } else if (latest.operation === 'texture.optimize') {
      const before = Number(resultReport.texture_bytes_before ?? 0);
      const after = Number(resultReport.texture_bytes_after ?? 0);
      notify('success', `Texture optimization complete. Texture data: ${formatSize(before)} → ${formatSize(after)}.`);
    } else if (latest.operation === 'mesh.prepare') {
      const levels = Array.isArray(resultReport.lods) ? resultReport.lods.length : 0;
      notify('success', `Model ready: ${Number(resultReport.triangles_after ?? 0).toLocaleString()} triangles, ${formatSize(Number(resultReport.output_bytes ?? 0))}.`,
        levels ? `Saved ${levels} detail level${levels === 1 ? '' : 's'}. Download them with Detail levels.` : undefined);
    } else if (latest.operation === 'mesh.repart_views') {
      notify('success', 'Views ready. Choose a part in Separate a part.');
    } else if (latest.operation === 'mesh.repart') {
      notify('success', `Part separated: ${Number(resultReport.part_triangles ?? 0).toLocaleString()} triangles.`,
        'Use Parts below the model to highlight it.');
    } else if (latest.operation === 'mesh.retopology') {
      const projection = resultReport.appearance_projection;
      const coverage = projection && typeof projection === 'object'
        ? Number((projection as Record<string, unknown>).projection_coverage)
        : Number.NaN;
      const projectionNotice = Number.isFinite(coverage)
        ? ` Supported base-color and metallic-roughness maps passed ${(coverage * 100).toFixed(1)}% projection coverage in the preview.`
        : ' No appearance maps were projected.';
      notify('success', `Experimental retopology complete.${projectionNotice}`);
    } else if (latest.operation === 'uv.unwrap') {
      const width = Number(resultReport.atlas_width ?? 0);
      const height = Number(resultReport.atlas_height ?? 0);
      const size = width && height ? ` at ${width}×${height}px` : '';
      notify('success', `Atlas UV unwrap and same-mesh texture rebake complete${size}.`);
    } else if (latest.operation === 'mesh.simplify') {
      notify('success', 'Mesh simplification complete. Your original file is unchanged.');
    } else {
      notify('success', `${operationLabel(latest.operation)} complete.`);
    }
    return;
  }
  if (latest.state === 'failed') {
    notify('error', `${operationLabel(latest.operation)} failed.`, latest.error?.message);
    return;
  }
  if (latest.state === 'cancelled') {
    notify('success', cancelJobNotice(latest));
    return;
  }
}
