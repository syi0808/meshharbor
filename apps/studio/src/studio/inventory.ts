import type { AssetPageFilters } from './api';
import type { Asset, AssetKind } from './types';

export type AssetOriginFilter = 'all' | 'original' | 'derived';
export interface AssetBrowserFilters {
  query: string;
  kind: AssetKind;
  origin: AssetOriginFilter;
  allVersions?: boolean;
}

export const EMPTY_ASSET_BROWSER_FILTERS: AssetBrowserFilters = { query: '', kind: 'mesh', origin: 'all' };

export function toAssetPageFilters(filters: AssetBrowserFilters): AssetPageFilters {
  const query = filters.query.trim();
  return {
    ...(query ? { query } : {}),
    kind: filters.kind,
    ...(filters.kind === 'mesh' && !filters.allVersions ? { modelsOnly: true } : {}),
    ...(filters.origin === 'all' ? {} : { derived: filters.origin === 'derived' }),
  };
}

export function matchesAssetBrowserFilters(asset: Asset, filters: AssetBrowserFilters): boolean {
  if (asset.trashed) return false;
  const displayName = filters.allVersions ? asset.name : asset.model?.name ?? asset.name;
  const derived = filters.allVersions ? Boolean(asset.source_asset_id || asset.metadata.origin === 'generated')
    : asset.model?.generated ?? Boolean(asset.source_asset_id);
  return (!filters.query || displayName.toLowerCase().includes(filters.query.toLowerCase()))
    && asset.kind === filters.kind
    && (filters.origin === 'all' || derived === (filters.origin === 'derived'));
}

export function inventoryAssetKey(asset: Asset, filters: AssetBrowserFilters): string {
  return filters.allVersions ? asset.id : asset.model?.id ?? asset.id;
}

export function mergeCachedAssets(incoming: Asset[], cached: Asset[]): Asset[] {
  const ids = new Set(incoming.map(asset => asset.id));
  const models = new Map(incoming.flatMap(asset => asset.model ? [[asset.model.id, asset] as const] : []));
  return [...incoming, ...cached.filter(asset => !ids.has(asset.id)).map(asset => {
    const updated = asset.model && models.get(asset.model.id);
    return updated ? { ...asset, model: updated.model, trashed: updated.trashed } : asset;
  })];
}

export function clampAssetSearchQuery(query: string): string {
  let byteLength = 0;
  let bounded = '';
  for (const character of query.trim()) {
    const characterBytes = new TextEncoder().encode(character).byteLength;
    if (byteLength + characterBytes > 256) break;
    bounded += character;
    byteLength += characterBytes;
  }
  return bounded;
}

export function formatSize(size: number) {
  return size < 1024 ? `${size} B` : size < 1024 * 1024 ? `${(size / 1024).toFixed(0)} KiB` : `${(size / (1024 * 1024)).toFixed(2)} MiB`;
}
