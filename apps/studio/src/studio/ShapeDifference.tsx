import { useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Spinner } from '@/components/ui/spinner';
import { engineProblem, type MeshHarborApi } from './api';
import { HelpTip } from './HelpTip';
import type { MeshComparison } from './types';

const share = (relative: number) => relative > 0 && relative < 0.0001 ? '<0.01%' : `${(relative * 100).toFixed(2)}%`;

/** Measures how far the surface of a result is from its original, on request. */
export function ShapeDifference({ api, sourceId, resultId, disabled }: {
  api: MeshHarborApi; sourceId: string; resultId: string; disabled: boolean;
}) {
  const [measuring, setMeasuring] = useState<AbortController | null>(null);
  const [outcome, setOutcome] = useState<MeshComparison | string | null>(null);
  useEffect(() => () => measuring?.abort(), [measuring]);

  async function measure() {
    const controller = new AbortController();
    setMeasuring(controller);
    setOutcome(null);
    try {
      const comparison = await api.compareMeshes(resultId, sourceId, controller.signal);
      if (!controller.signal.aborted) setOutcome(comparison);
    } catch (cause) {
      if (!controller.signal.aborted) setOutcome(engineProblem(cause, 'Could not compare the two models.'));
    } finally {
      if (!controller.signal.aborted) setMeasuring(null);
    }
  }

  if (outcome === null) return <Button variant="outline" size="xs" disabled={disabled || measuring !== null} onClick={() => void measure()}>
    {measuring && <Spinner aria-hidden="true" />}{measuring ? 'Measuring…' : 'Measure shape difference'}
  </Button>;
  if (typeof outcome === 'string') return <span role="status">{outcome}</span>;
  return <span role="status" className="flex flex-wrap items-center gap-x-4 gap-y-1">
    <span>Average distance <strong>{share(outcome.chamfer.relative)}</strong></span>
    <span>95% within <strong>{share(outcome.hausdorff.p95.relative)}</strong></span>
    <span>Largest <strong>{share(outcome.hausdorff.max.relative)}</strong></span>
    <span className="flex items-center gap-1">Same direction <strong>{Math.round(outcome.normal_agreement * 100)}%</strong>
      <HelpTip label="About shape difference">Distances between the two surfaces, as a share of the diagonal of the original’s bounding box. Same direction tells how parallel the surfaces are, which shows lost creases and smoothing.</HelpTip></span>
    {outcome.flipped_normals > 0.05 && <span>Faces the other way <strong>{Math.round(outcome.flipped_normals * 100)}%</strong></span>}
  </span>;
}
