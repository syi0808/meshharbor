import { useEffect, useState } from 'react';
import { assetComparisonPairForSelection, type AssetComparisonPair, type MeshHarborApi } from './api';
import type { Asset } from './types';

/** The original of the selected result, with which the preview shares its framing. */
export function useComparisonPreview({ api, connected, assets, selectedAsset, pair }: {
  api: MeshHarborApi;
  connected: boolean;
  assets: Asset[];
  selectedAsset: Asset | null;
  pair: AssetComparisonPair | null;
}) {
  const [loadedSource, setLoadedSource] = useState<Asset | null>(null);
  const selectedId = selectedAsset?.id ?? null;
  // Keep the viewing frame while the active job temporarily hides comparison controls.
  const shown = assetComparisonPairForSelection(assets, selectedId, pair);
  const sourceId = selectedAsset?.kind === 'mesh' ? shown?.inputAssetId ?? null : null;
  const knownSource = sourceId ? assets.find(asset => asset.id === sourceId) ?? null : null;
  useEffect(() => {
    if (!sourceId || knownSource || !connected) return;
    let current = true;
    void api.derivedAsset(sourceId).then(source => {
      if (current && source.id === sourceId) setLoadedSource(source);
    }).catch(() => {
      // The preview remains usable without shared framing. Selecting Original will surface a load error if necessary.
    });
    return () => { current = false; };
  }, [api, connected, knownSource, sourceId]);

  const source = knownSource ?? (loadedSource?.id === sourceId ? loadedSource : null);
  const result = assets.find(asset => asset.id === shown?.resultAssetId);
  if (source?.kind !== 'mesh' || result?.kind !== 'mesh' || result.source_asset_id !== source.id
    || (selectedId !== source.id && selectedId !== result.id)) return null;
  return {
    result,
    preview: {
      groupId: `${source.id}:${result.id}`,
      sourceAsset: source,
      resultAssetId: result.id,
      side: selectedId === source.id ? 'source' as const : 'result' as const,
    },
  };
}
