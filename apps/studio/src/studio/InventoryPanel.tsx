import { ArrowsClockwiseIcon, CubeIcon, PlusIcon } from '@phosphor-icons/react';
import { useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Empty, EmptyDescription, EmptyHeader } from '@/components/ui/empty';
import { Field, FieldLabel } from '@/components/ui/field';
import { Input } from '@/components/ui/input';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import type { MeshHarborApi } from './api';
import { AssetGalleryCard } from './AssetGalleryCard';
import { Disclosure } from './Disclosure';
import { EMPTY_ASSET_BROWSER_FILTERS, inventoryAssetKey, matchesAssetBrowserFilters } from './inventory';
import { InventorySearch } from './InventorySearch';
import { generationJobName } from './job-activity';
import { PendingGenerationCards } from './JobsPanel';
import { LibraryManager } from './LibraryManager';
import type { createPreviewLoader } from './preview-requests';
import type { Asset, Job } from './types';
import type { AssetLibrary } from './useAssetLibrary';

const galleryGrid = 'grid min-w-0 grid-cols-2 gap-2 @min-[380px]:grid-cols-3';

export function InventoryPanel({
  api, library, selectedAsset, shownIds, pendingJobs, selectedPendingId, sources, loadPreview, connected, busy, running, downloading,
  onImport, onSelect, onSelectPending, onDragImage, onChange, onEmptied, onOpenAsset, onDownloadArtifact,
}: {
  api: MeshHarborApi;
  library: AssetLibrary;
  selectedAsset: Asset | null;
  /** The assets on screen. They stay listed when the filters hide them. */
  shownIds: ReadonlySet<string>;
  pendingJobs: Job[];
  selectedPendingId: string | null;
  sources: ReadonlyMap<string, string>;
  loadPreview: ReturnType<typeof createPreviewLoader>;
  connected: boolean;
  busy: boolean;
  running: boolean;
  downloading: boolean;
  onImport: (files: FileList) => void;
  onSelect: (asset: Asset) => void;
  onSelectPending: (job: Job) => void;
  onDragImage: (image: Asset | null) => void;
  onChange: (asset: Asset) => Promise<void>;
  onEmptied: () => Promise<void>;
  onOpenAsset: (id: string) => void;
  onDownloadArtifact: (id: string) => void;
}) {
  const modelInput = useRef<HTMLInputElement>(null);
  const imageInput = useRef<HTMLInputElement>(null);
  const { assets, filters } = library;
  const { kind } = filters;
  const matching = library.inventoryAssets.filter(asset => matchesAssetBrowserFilters(asset, filters));
  const listedKeys = new Set(matching.map(asset => inventoryAssetKey(asset, filters)));
  const shownKeys = new Set(assets.filter(asset => shownIds.has(asset.id)).map(asset => inventoryAssetKey(asset, filters)));
  const pinned = assets.filter(asset => {
    const key = inventoryAssetKey(asset, filters);
    if (asset.trashed || asset.kind !== kind || (!filters.allVersions && asset.model && asset.id !== asset.model.current_asset_id)
      || !shownKeys.has(key) || listedKeys.has(key)) return false;
    listedKeys.add(key);
    return true;
  });
  const pending = kind !== 'mesh' ? [] : pendingJobs.filter(job => job.id === selectedPendingId
    || (filters.origin !== 'original' && generationJobName(job, sources).toLowerCase().includes(filters.query.toLowerCase())));

  function renderCard(asset: Asset) {
    const key = inventoryAssetKey(asset, filters);
    return <AssetGalleryCard key={key} asset={asset} loadPreview={loadPreview} showVersion={filters.allVersions}
      selected={selectedAsset !== null && key === inventoryAssetKey(selectedAsset, filters)}
      onDragImage={onDragImage} onSelect={() => onSelect(asset)} />;
  }

  return <Tabs value={kind} onValueChange={next => {
    if (next === 'mesh' || next === 'image') library.applyFilters({ ...EMPTY_ASSET_BROWSER_FILTERS, kind: next });
  }} className="@container min-w-0 text-xs" id="asset-library">
    <input ref={modelInput} className="sr-only" aria-label="Choose 3D model files" tabIndex={-1} type="file" multiple accept=".glb,.fbx,.obj,.stl,.zip,model/gltf-binary"
      onChange={event => { if (event.currentTarget.files) onImport(event.currentTarget.files); event.currentTarget.value = ''; }} />
    <input ref={imageInput} className="sr-only" aria-label="Choose image files" tabIndex={-1} type="file" multiple accept=".png,.jpg,.jpeg,image/png,image/jpeg"
      onChange={event => { if (event.currentTarget.files) onImport(event.currentTarget.files); event.currentTarget.value = ''; }} />
    <TabsList aria-label="Asset types" className="mx-3 mt-2 grid w-auto grid-cols-2">
      <TabsTrigger value="mesh">3D models</TabsTrigger>
      <TabsTrigger value="image">Images</TabsTrigger>
    </TabsList>
    <TabsContent value={kind} className="focus-visible:outline-ring">
      <div className="grid min-w-0 gap-2 border-b px-3 py-3">
        <div className="flex min-w-0 items-center gap-2">
          <Button variant="outline" size="sm" className="min-w-0 flex-1 justify-center" disabled={busy || !connected}
            onClick={() => (kind === 'mesh' ? modelInput : imageInput).current?.click()}>
            {kind === 'mesh' ? <><CubeIcon aria-hidden="true" /> Open model</> : <><PlusIcon aria-hidden="true" /> Import images</>}
          </Button>
          <LibraryManager api={api} selected={selectedAsset?.kind === kind ? selectedAsset : null}
            disabled={busy || running || !connected} onChange={onChange} onEmptied={onEmptied} />
          <Button variant="ghost" size="icon-sm" aria-label="Refresh assets" title="Refresh assets"
            onClick={() => void library.refresh()} disabled={!connected}><ArrowsClockwiseIcon aria-hidden="true" /></Button>
        </div>
        {(assets.length > 0 || library.filtered) && <InventorySearch filters={filters} active={library.filtered}
          disabled={!connected} query={library.searchInput} onApply={library.applyFilters} onSearchInput={library.changeSearch} />}
        <FindById busy={busy} downloading={downloading} connected={connected} onOpenAsset={onOpenAsset} onDownloadArtifact={onDownloadArtifact} />
      </div>
      <div className="grid min-w-0 gap-3 px-3 py-3">
        {kind === 'mesh' && <PendingGenerationCards jobs={pending} sources={sources} selectedId={selectedPendingId} onSelect={onSelectPending} />}
        {matching.length > 0 && <p className="text-xs text-muted-foreground" aria-live="polite">
          {library.loading ? 'Loading assets…' : `${matching.length} loaded ${library.filtered ? 'result' : 'asset'}${matching.length === 1 ? '' : 's'}`}
        </p>}
        {matching.length === 0
          ? !pending.length && <Empty role="status"><EmptyHeader><EmptyDescription>
              {library.loading ? 'Loading assets…' : library.filtered
                ? 'No matching assets' : kind === 'mesh' ? 'Opened models and 3D results appear here' : 'Imported images appear here'}
            </EmptyDescription></EmptyHeader></Empty>
          : <div className={galleryGrid}>{matching.map(renderCard)}</div>}
        {pinned.length > 0 && <section className="grid grid-cols-1 gap-2 border-t pt-3" aria-label="Current selection and comparison">
          <h3 className="text-xs text-muted-foreground">Current selection</h3>
          <div className={galleryGrid}>{pinned.map(renderCard)}</div>
        </section>}
        {library.nextCursor && <div className="flex justify-center">
          <Button type="button" variant="outline" size="sm" onClick={() => void library.refresh(true)} disabled={library.loading || !connected}>
            {library.loading ? 'Loading…' : 'Load more assets'}
          </Button>
        </div>}
      </div>
    </TabsContent>
  </Tabs>;
}

function FindById({ busy, downloading, connected, onOpenAsset, onDownloadArtifact }: {
  busy: boolean;
  downloading: boolean;
  connected: boolean;
  onOpenAsset: (id: string) => void;
  onDownloadArtifact: (id: string) => void;
}) {
  const [draft, setDraft] = useState('');
  const id = draft.trim();
  return <Disclosure className="min-w-0 text-muted-foreground" title="Find by ID">
    <form className="mt-2 grid gap-2" onSubmit={event => { event.preventDefault(); onOpenAsset(id); }}>
      <Field>
        <FieldLabel htmlFor="stored-item-id">Asset or artifact ID</FieldLabel>
        <Input id="stored-item-id" value={draft} onChange={event => setDraft(event.currentTarget.value)} />
      </Field>
      <div className="flex flex-wrap gap-1">
        <Button type="submit" variant="outline" size="sm" disabled={!id || busy || !connected}>Open asset</Button>
        <Button type="button" variant="outline" size="sm" disabled={!id || downloading || !connected}
          onClick={() => onDownloadArtifact(id)}>Download artifact</Button>
      </div>
    </form>
  </Disclosure>;
}
