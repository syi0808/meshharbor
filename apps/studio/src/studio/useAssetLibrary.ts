import { useCallback, useRef, useState } from 'react';
import { LatestRequestGuard, type MeshHarborApi } from './api';
import { clampAssetSearchQuery, EMPTY_ASSET_BROWSER_FILTERS, inventoryAssetKey, matchesAssetBrowserFilters, mergeCachedAssets, toAssetPageFilters, type AssetBrowserFilters } from './inventory';
import { notify } from './notify';
import type { Asset } from './types';
import { useLatestState } from './useLatestState';

const ASSET_PAGE_SIZE = 50;

/**
 * The inventory page with its filters, and every asset Studio knows about.
 * `shownIds` names the assets that must stay known when the page changes.
 */
export function useAssetLibrary({ api, connected, shownIds }: {
  api: MeshHarborApi;
  connected: boolean;
  shownIds: (assets: Asset[]) => (string | null | undefined)[];
}) {
  const [assets, setAssets] = useState<Asset[]>([]);
  const [inventoryAssets, setInventoryAssets] = useState<Asset[]>([]);
  const [filters, setFilters, filtersRef] = useLatestState<AssetBrowserFilters>(EMPTY_ASSET_BROWSER_FILTERS);
  const [searchInput, setSearchInput, searchInputRef] = useLatestState('');
  // Counts searches and filter changes, so an import does not undo a later one.
  const browserRevision = useRef(0);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const requests = useRef(new LatestRequestGuard());

  /** Shows a new or changed asset in the inventory if it belongs on this page. */
  const publish = useCallback((asset: Asset) => {
    const current = filtersRef.current;
    const listed = current.allVersions || !asset.model || asset.model.current_asset_id === asset.id;
    if (!listed || !matchesAssetBrowserFilters(asset, current)) return;
    const key = inventoryAssetKey(asset, current);
    setInventoryAssets(items => {
      if (items.some(item => inventoryAssetKey(item, current) === key)) {
        return items.map(item => inventoryAssetKey(item, current) === key ? asset : item);
      }
      return key === asset.id ? [asset, ...items] : items;
    });
  }, [filtersRef]);

  /** Remembers a fresh record and brings other versions of its model up to date. */
  const merge = useCallback((asset: Asset) => setAssets(current => mergeCachedAssets([asset], current)), []);

  const receive = useCallback((asset: Asset) => {
    publish(asset);
    merge(asset);
  }, [merge, publish]);

  const add = useCallback((added: Asset[]) => {
    const ids = new Set(added.map(asset => asset.id));
    setAssets(current => [...added, ...current.filter(asset => !ids.has(asset.id))]);
  }, []);

  /** Resolves to an error message, null after a load, or undefined if it was superseded. */
  async function requestPage(next: AssetBrowserFilters, append: boolean): Promise<string | null | undefined> {
    if (!connected) return;
    const cursor = append ? nextCursor : null;
    if (append && !cursor) return;

    const requestId = requests.current.begin();
    setFilters(next);
    setLoading(true);
    if (!append) setNextCursor(null);
    try {
      const page = await api.assetPage(ASSET_PAGE_SIZE, cursor, toAssetPageFilters(next));
      if (!requests.current.isCurrent(requestId)) return;
      setInventoryAssets(current => {
        if (!append) return page.items;
        const pageKeys = new Set(page.items.map(asset => inventoryAssetKey(asset, next)));
        return [...current.filter(asset => !pageKeys.has(inventoryAssetKey(asset, next))), ...page.items];
      });
      setAssets(current => {
        const shown = shownIds(current);
        const selected = shown.at(-1);
        const kept = [...shown, current.find(asset => asset.id === selected)?.model?.current_asset_id];
        const pageIds = new Set(page.items.map(asset => asset.id));
        return mergeCachedAssets(page.items, current.filter(asset =>
          !pageIds.has(asset.id) && (append || kept.includes(asset.id))));
      });
      setNextCursor(page.next_cursor);
      return null;
    } catch (cause) {
      if (!requests.current.isCurrent(requestId)) return;
      return cause instanceof Error
        ? 'Could not load the asset library. ' + cause.message
        : 'Could not load the asset library.';
    } finally {
      if (requests.current.isCurrent(requestId)) setLoading(false);
    }
  }

  async function refresh(append = false) {
    const result = await requestPage(filters, append);
    if (result === null) notify('success', append ? 'More assets loaded.' : 'Asset library refreshed.');
    else if (result) notify('error', result);
  }

  function applyFilters(next: AssetBrowserFilters) {
    const normalized = { ...next, query: clampAssetSearchQuery(next.query) };
    browserRevision.current += 1;
    setSearchInput(normalized.query);
    if (!connected) {
      setFilters(normalized);
      return;
    }
    void requestPage(normalized, false).then(problem => { if (problem) notify('error', problem); });
  }

  function changeSearch(value: string) {
    browserRevision.current += 1;
    setSearchInput(value);
  }

  /** Drops running page requests. The library shows as loading until `settle`. */
  const beginConnecting = useCallback(() => {
    requests.current.invalidate();
    setLoading(true);
  }, []);
  const settle = useCallback(() => setLoading(false), []);

  /** Reads the first page after connecting. Call the result to show it. */
  const loadFirstPage = useCallback(async () => {
    const page = await api.assetPage(ASSET_PAGE_SIZE, null, toAssetPageFilters(filtersRef.current));
    return () => {
      setInventoryAssets(page.items);
      setAssets(current => {
        const pageIds = new Set(page.items.map(asset => asset.id));
        const kept = new Set(shownIds(current));
        return mergeCachedAssets(page.items, current.filter(asset => kept.has(asset.id) && !pageIds.has(asset.id)));
      });
      setNextCursor(page.next_cursor);
      return page.items;
    };
  }, [api, filtersRef, shownIds]);

  return {
    /** Whether filters hide some of the assets of the shown kind. */
    filtered: filters.query !== '' || filters.origin !== 'all' || filters.allVersions === true,
    assets, inventoryAssets, filters, filtersRef, searchInput, setSearchInput, searchInputRef, browserRevision, nextCursor, loading,
    publish, merge, receive, add, requestPage, refresh, applyFilters, changeSearch, beginConnecting, settle, loadFirstPage,
  };
}
export type AssetLibrary = ReturnType<typeof useAssetLibrary>;
