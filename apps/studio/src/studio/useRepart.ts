import { useCallback, useEffect, useState } from 'react';
import { engineProblem, type MeshHarborApi } from './api';
import { NOTHING_SELECTED, repartParameters, type PartSelection } from './repart';
import type { RepartViews } from './types';

/** The rendered views of a model and the part selected in them. Without `check`, the views are left alone. */
export function useRepart(api: MeshHarborApi, assetId: string | null, check: boolean) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ assetId: string; views: RepartViews | null; problem: string | null } | null>(null);
  const [selected, setSelected] = useState<{ assetId: string; selection: PartSelection } | null>(null);

  useEffect(() => {
    setResult(null);
    if (assetId === null || !check) return;
    const controller = new AbortController();
    void api.repartViews(assetId, controller.signal).then(views => {
      if (!controller.signal.aborted) setResult({ assetId, views, problem: null });
    }).catch(cause => {
      if (controller.signal.aborted) return;
      setResult({ assetId, views: null, problem: engineProblem(cause, 'Could not check the views of this model.') });
    });
    return () => controller.abort();
  }, [api, assetId, attempt, check]);

  const current = result?.assetId === assetId ? result : null;
  return {
    checking: check && assetId !== null && current === null,
    views: current?.views ?? null,
    problem: current?.problem ?? null,
    refresh: useCallback(() => setAttempt(count => count + 1), []),
    /** Kept while the user looks at other models, so a selection can be refined after its result. */
    selection: selected !== null && selected.assetId === assetId ? selected.selection : NOTHING_SELECTED,
    select(selection: PartSelection) { if (assetId !== null) setSelected({ assetId, selection }); },
    loadView: useCallback((view: number, signal: AbortSignal) => assetId === null
      ? Promise.reject(new Error('Choose a 3D model first.')) : api.repartView(assetId, view, signal), [api, assetId]),
    loadPreview: useCallback((selection: PartSelection, signal: AbortSignal) => assetId === null
      ? Promise.reject(new Error('Choose a 3D model first.')) : api.previewRepart(assetId, repartParameters(selection), signal), [api, assetId]),
  };
}

export type RepartForm = ReturnType<typeof useRepart>;
