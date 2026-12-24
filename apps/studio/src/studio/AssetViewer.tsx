import { CubeIcon, DownloadSimpleIcon, FileImageIcon, ImageSquareIcon } from '@phosphor-icons/react';
import { useCallback, useMemo, type ReactNode } from 'react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Separator } from '@/components/ui/separator';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { quadTopologyArtifact, type AssetComparisonPair, type AssetComparisonSide, type MeshHarborApi } from './api';
import { AssetFormatExport } from './AssetFormatExport';
import { BlenderExport } from './BlenderExport';
import { DetailLevels } from './DetailLevels';
import { formatSize } from './inventory';
import { jobReportMatchesAsset, jobResultCardModel } from './job-report';
import { meshCapabilities, studioOperationLabel } from './mesh-tools';
import { ModelVersionHistory } from './ModelVersionHistory';
import { notify } from './notify';
import { OperationReport } from './OperationReport';
import type { createPreviewLoader } from './preview-requests';
import { PreviewSurface } from './PreviewSurface';
import { ShapeDifference } from './ShapeDifference';
import type { StudioTheme } from './theme';
import type { Asset, Job } from './types';
import type { AssetExport } from './useAssetExport';
import type { useComparisonPreview } from './useComparisonPreview';
import { formatVersionSizes, shouldHighlightExport } from './workbench-state';

type Comparison = ReturnType<typeof useComparisonPreview>;

/** The selected asset: its preview, its numbers, and what can be done with its files. */
export function AssetViewer({
  api, asset, pair, comparison, loadingSide, reportJob, loadPreview, theme, connected, busy, running, files,
  onCompare, onViewVersion, onUseAsReference,
}: {
  api: MeshHarborApi;
  asset: Asset;
  /** The original and result to switch between, if there are any. */
  pair: AssetComparisonPair | null;
  comparison: Comparison;
  loadingSide: AssetComparisonSide | null;
  reportJob: Job | null;
  loadPreview: ReturnType<typeof createPreviewLoader>;
  theme: StudioTheme;
  connected: boolean;
  busy: boolean;
  running: boolean;
  files: AssetExport;
  onCompare: (side: AssetComparisonSide) => void;
  onViewVersion: (asset: Asset) => void;
  onUseAsReference: () => void;
}) {
  const isResult = pair ? pair.resultAssetId === asset.id : Boolean(asset.source_asset_id || asset.model?.generated);
  const side: AssetComparisonSide = isResult ? 'result' : 'source';
  const report = useMemo(() => jobReportMatchesAsset(reportJob, asset.id) ? jobResultCardModel(reportJob) : null, [asset.id, reportJob]);
  const reportPreviewError = useCallback((message: string) => notify('error', `Preview: ${message}`), []);

  return <div className="flex min-h-0 min-w-0 flex-1 flex-col">
    <div className="flex shrink-0 flex-wrap items-center gap-2 border-b bg-card p-2 text-card-foreground">
      <div className="flex min-w-0 flex-1 items-center justify-between gap-2 max-sm:basis-full">
        <div className="flex min-w-0 items-center gap-2 text-xs">
          {asset.kind === 'image' ? <FileImageIcon aria-hidden="true" /> : <CubeIcon aria-hidden="true" />} <span className="truncate font-medium" title={asset.name}>{asset.model?.name ?? asset.name}</span>
        </div>
        {pair && <Tabs className="shrink-0" activationMode="manual" value={side} onValueChange={value => {
          if ((value === 'source' || value === 'result') && value !== side) onCompare(value);
        }}>
          <TabsList aria-label="Preview version" aria-busy={loadingSide !== null}>
            {(['source', 'result'] as const).map(value => <TabsTrigger key={value} id={`preview-tab-${value}`} value={value}
              aria-controls="preview-asset" disabled={loadingSide !== null || busy || !connected}>
              {value === 'source' ? 'Original' : 'Result'}
            </TabsTrigger>)}
          </TabsList>
        </Tabs>}
      </div>
      {asset.kind === 'image' && <Button variant="secondary" size="sm" disabled={busy || running} onClick={onUseAsReference}>
        <ImageSquareIcon data-icon="inline-start" aria-hidden="true" /> Use as reference
      </Button>}
    </div>
    {asset.trashed && <p role="status" className="shrink-0 border-b bg-muted px-3 py-2 text-xs">
      This model is in Trash. You can preview or export it. Restore it in Inventory → Manage library to edit it.
    </p>}
    <div id="preview-asset" role={pair ? 'tabpanel' : undefined} aria-labelledby={pair ? `preview-tab-${side}` : undefined}
      tabIndex={pair ? 0 : undefined} className="flex min-h-0 flex-1 flex-col">
      <PreviewSurface asset={asset} comparison={comparison?.preview ?? null} loadModel={loadPreview} onError={reportPreviewError} theme={theme} />
    </div>
    {comparison && <ComparisonStats source={comparison.preview.sourceAsset} result={comparison.result}>
      <ShapeDifference key={`${comparison.preview.sourceAsset.id}:${comparison.result.id}`} api={api} sourceId={comparison.preview.sourceAsset.id} resultId={comparison.result.id}
        disabled={!connected} />
    </ComparisonStats>}
    <AssetFacts asset={asset} />
    {report && <OperationReport report={report} />}
    <FileActions api={api} asset={asset} files={files} connected={connected} busy={busy} loading={loadingSide !== null}
      highlight={shouldHighlightExport(side, running, connected)} onViewVersion={onViewVersion} />
  </div>;
}

function ComparisonStats({ source, result, children }: { source: Asset; result: Asset; children: ReactNode }) {
  const before = source.metadata.triangles;
  const after = result.metadata.triangles;
  const sizes = formatVersionSizes(source.byte_size, result.byte_size);
  return <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 border-t bg-card px-3 py-2 text-xs tabular-nums text-muted-foreground [&_strong]:font-medium [&_strong]:text-foreground" role="group" aria-label="Original to result comparison">
    {typeof before === 'number' && typeof after === 'number' && <span>Triangles <strong>{before.toLocaleString()} → {after.toLocaleString()}</strong></span>}
    {sizes && <span>GLB size <strong>{sizes}</strong></span>}
    {children}
  </div>;
}

function isFbx(asset: Asset) {
  return asset.mime_type === 'application/vnd.autodesk.fbx';
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return <div className="grid gap-1 [&>span]:text-muted-foreground [&>strong]:font-medium"><span>{label}</span><strong>{children}</strong></div>;
}

function AssetFacts({ asset }: { asset: Asset }) {
  const meshes = Number(asset.metadata.mesh_count ?? 0);
  const contents = asset.kind === 'image' ? 'Reference image' : `${meshes} mesh${meshes === 1 ? '' : 'es'}`;
  const png = asset.mime_type === 'image/png';
  return <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-t bg-card px-3 py-2 text-xs tabular-nums">
    <div className="flex items-center gap-2 text-muted-foreground">
      <Badge variant="outline">{isFbx(asset) ? 'FBX' : asset.kind === 'mesh' ? 'GLB' : png ? 'PNG' : 'JPG'}</Badge>
      <span>{formatSize(asset.byte_size)}{!isFbx(asset) && ` · ${contents}`}</span>
    </div>
    <Separator orientation="vertical" className="ml-auto hidden h-4 sm:block" />
    {meshCapabilities(asset).isMesh && <>
      <Fact label="Triangles">{Number(asset.metadata.triangles ?? 0).toLocaleString()}</Fact>
      <Fact label="Materials">{Number(asset.metadata.material_count ?? 0)}</Fact>
    </>}
    {asset.kind === 'image' && <Fact label="Input">{png ? 'PNG' : 'JPEG'}</Fact>}
    <Fact label={asset.model_version ? `Version ${asset.model_version}` : 'Version'}>
      {asset.model ? asset.id === asset.model.current_asset_id ? 'Current' : 'Historical'
        : asset.source_asset_id ? 'Result' : 'Original'}
    </Fact>
  </div>;
}

function FileActions({ api, asset, files, connected, busy, loading, highlight, onViewVersion }: {
  api: MeshHarborApi;
  asset: Asset;
  files: AssetExport;
  connected: boolean;
  busy: boolean;
  /** Whether another version is being opened. */
  loading: boolean;
  highlight: boolean;
  onViewVersion: (asset: Asset) => void;
}) {
  if (asset.kind === 'image') return <div className="flex shrink-0 justify-end border-t bg-card px-3 py-2">
    <Button variant="secondary" size="sm" disabled={files.downloading || !connected} onClick={() => files.save(asset)}>
      <DownloadSimpleIcon aria-hidden="true" /> Export image
    </Button>
  </div>;

  const disabled = files.downloading || loading || !connected;
  const quads = quadTopologyArtifact(asset);
  const cloudExport = asset.artifacts.find(artifact => artifact.kind === 'cloud_export');
  const cloudFormat = asset.metadata.output_format;
  const cloudLabel = cloudFormat === 'gltf' ? 'glTF' : String(cloudFormat ?? '').toUpperCase();
  const label = isFbx(asset) ? 'FBX' : 'GLB';
  // The provider's own export is what the user asked for, so it goes first.
  const highlightAsset = highlight && !cloudExport;
  return <div className="flex shrink-0 flex-wrap justify-end gap-2 border-t bg-card px-3 py-2" role="group" aria-label="File actions">
    {asset.model && <div className="mr-auto">
      <ModelVersionHistory key={asset.model.id} api={api} model={asset.model} viewingId={asset.id} readOnly={Boolean(asset.trashed)}
        disabled={!connected || busy || loading} operationLabel={studioOperationLabel} onView={onViewVersion} />
    </div>}
    {quads && <Button variant="secondary" size="sm" title="Editable quad topology without textures or UVs" disabled={disabled} onClick={() => files.save(asset, quads)}>Quad OBJ</Button>}
    <DetailLevels asset={asset} disabled={disabled} onDownload={artifact => files.save(asset, artifact)} />
    {meshCapabilities(asset).isMesh && <BlenderExport api={api} asset={asset} disabled={loading || !connected} />}
    <AssetFormatExport key={asset.id} original={isFbx(asset) ? 'fbx' : 'glb'} disabled={disabled} onExport={format => files.convert(asset, format)} />
    <Button variant={highlightAsset ? 'default' : 'secondary'} size="sm" data-review-action={highlightAsset || undefined} aria-label={`Export selected ${label}`}
      disabled={disabled} onClick={() => files.save(asset)}><DownloadSimpleIcon aria-hidden="true" /> Export {label}</Button>
    {cloudExport && <Button variant={highlight ? 'default' : 'secondary'} size="sm" data-review-action={highlight || undefined} disabled={disabled}
      onClick={() => files.save(asset, cloudExport)}><DownloadSimpleIcon aria-hidden="true" /> Export {cloudLabel}{cloudExport.mime_type === 'application/zip' && ' (ZIP)'}</Button>}
  </div>;
}
