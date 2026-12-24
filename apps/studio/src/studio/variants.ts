import { isActiveJob } from './api.ts';
import type { Asset, Job } from './types';

export const MAX_VARIANTS = 8;

/**
 * The jobs of the request that made the shown model or job, by seed. Empty if
 * there is nothing to choose between. Models that are gone or in Trash are left out.
 */
export function variantJobs(jobs: readonly Job[], shown: { job?: Job | null; assetId: string | null }, assets: readonly Asset[]): Job[] {
  const batch = (shown.job ?? (shown.assetId === null ? undefined
    : jobs.find(job => job.result?.asset_id === shown.assetId)))?.parameters?.batch_id;
  if (!batch) return [];
  // A retry has the same seed as the job that it repeats.
  const bySeed = new Map<number, Job>();
  for (const job of jobs) {
    if (job.parameters?.batch_id !== batch || job.state === 'cancelled') continue;
    const assetId = job.result?.asset_id;
    if (assetId && !assets.some(asset => asset.id === assetId && !asset.trashed)) continue;
    const seed = job.parameters.seed ?? 0;
    const other = bySeed.get(seed);
    if (!other || Number(job.created_at) > Number(other.created_at)) bySeed.set(seed, job);
  }
  const variants = [...bySeed.entries()].sort(([left], [right]) => left - right).map(([, job]) => job);
  return variants.length > 1 ? variants : [];
}

/** What keeping one variant does to the others. */
export function otherVariants(variants: readonly Job[], keptAssetId: string) {
  const others = variants.filter(job => job.result?.asset_id !== keptAssetId);
  return {
    unfinished: others.filter(isActiveJob),
    assetIds: others.flatMap(job => job.result?.asset_id ? [job.result.asset_id] : []),
  };
}
