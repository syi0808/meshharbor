import { useEffect, useState } from 'react';
import { engineProblem } from './api';
import type { PartSelection } from './repart';

export type LoadPreview = (selection: PartSelection, signal: AbortSignal) => Promise<Blob>;

/** A picture of what the points select. The one before stays until it is replaced. */
export function usePartPreview(selection: PartSelection, load: LoadPreview) {
  const [mask, setMask] = useState<{ view: number; url: string } | null>(null);
  const [updating, setUpdating] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    setProblem(null);
    if (!selection.clicks.some(click => click.include)) {
      setMask(null);
      return;
    }
    const controller = new AbortController();
    setUpdating(true);
    void load(selection, controller.signal).then(blob => {
      if (!controller.signal.aborted) setMask({ view: selection.view, url: URL.createObjectURL(blob) });
    }).catch(cause => {
      if (controller.signal.aborted) return;
      setMask(null);
      setProblem(engineProblem(cause, 'The selection could not be shown.'));
    }).finally(() => { if (!controller.signal.aborted) setUpdating(false); });
    return () => {
      controller.abort();
      setUpdating(false);
    };
  }, [selection, load]);

  useEffect(() => () => { if (mask) URL.revokeObjectURL(mask.url); }, [mask]);

  return { url: mask?.view === selection.view ? mask.url : null, updating, problem };
}
