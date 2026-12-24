import { useCallback, useRef } from 'react';
import { assetComparisonPairForSelection, type AssetComparisonPair } from './api';
import type { Asset } from './types';
import { useLatestState } from './useLatestState';

/** The asset in the viewport and the original/result pair it is compared with. */
export function useAssetSelection() {
  const [selectedId, setSelectedId, selectedIdRef] = useLatestState<string | null>(null);
  const [comparisonPair, setComparisonPair, comparisonPairRef] = useLatestState<AssetComparisonPair | null>(null);
  // Counts choices, so slow work can tell that the user has moved on.
  const revision = useRef(0);

  const select = useCallback((id: string | null) => {
    revision.current += 1;
    setSelectedId(id);
  }, [setSelectedId]);

  /** Assets on screen, which stay known when the library shows another page. */
  const shownIds = useCallback((assets: Asset[]) => {
    const pair = comparisonPairRef.current ?? assetComparisonPairForSelection(assets, selectedIdRef.current, null);
    return [pair?.inputAssetId, pair?.resultAssetId, selectedIdRef.current];
  }, [comparisonPairRef, selectedIdRef]);

  return { selectedId, setSelectedId, selectedIdRef, comparisonPair, setComparisonPair, revision, select, shownIds };
}
