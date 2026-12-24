import { DownloadSimpleIcon } from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { Item, ItemActions, ItemContent, ItemDescription, ItemGroup, ItemTitle } from '@/components/ui/item';
import { formatSize } from './inventory';
import { detailLevels } from './mesh-tools';
import type { Artifact, Asset } from './types';

/** Downloads for the lower-detail files saved with a prepared model. */
export function DetailLevels({ asset, disabled, onDownload }: {
  asset: Asset;
  disabled: boolean;
  onDownload: (artifact: Artifact) => void;
}) {
  const levels = detailLevels(asset);
  if (levels.length === 0) return null;
  return <Dialog>
    <DialogTrigger asChild><Button variant="secondary" size="sm" disabled={disabled}>Detail levels</Button></DialogTrigger>
    <DialogContent>
      <DialogHeader>
        <DialogTitle>Detail levels</DialogTitle>
        <DialogDescription>Each file is a complete GLB for a greater viewing distance. The model itself is level 0.</DialogDescription>
      </DialogHeader>
      <ItemGroup aria-label="Detail levels">
        {levels.map(({ level, triangles, artifact }) => <Item key={artifact.id} role="listitem" variant="outline" size="xs">
          <ItemContent>
            <ItemTitle>Level {level}</ItemTitle>
            <ItemDescription>{triangles !== null && `${triangles.toLocaleString()} triangles · `}{formatSize(artifact.byte_size)}</ItemDescription>
          </ItemContent>
          <ItemActions>
            <Button variant="outline" size="sm" disabled={disabled} aria-label={`Download detail level ${level}`} onClick={() => onDownload(artifact)}>
              <DownloadSimpleIcon aria-hidden="true" /> Download
            </Button>
          </ItemActions>
        </Item>)}
      </ItemGroup>
    </DialogContent>
  </Dialog>;
}
