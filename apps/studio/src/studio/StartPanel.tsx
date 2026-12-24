import { CubeIcon, ImageSquareIcon } from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { MeshStudy } from './MeshStudy';

/** What the viewport shows while nothing is selected. */
export function StartPanel({ onBrowse, onCreate }: { onBrowse: () => void; onCreate: () => void }) {
  return <div className="flex min-h-0 flex-1 overflow-y-auto">
    <div className="m-auto grid w-full max-w-4xl items-center gap-4 p-4 @min-[42rem]:grid-cols-[minmax(0,22rem)_minmax(0,24rem)] @min-[42rem]:gap-8 sm:p-6">
      <div className="order-2 grid min-w-0 gap-4 @min-[42rem]:order-first">
        <h2 className="font-heading text-xl font-medium @min-[42rem]:text-3xl">Start with a model or an image</h2>
        <div className="flex flex-wrap gap-2">
          <Button onClick={onBrowse}><CubeIcon data-icon="inline-start" aria-hidden="true" /> Browse inventory</Button>
          <Button variant="outline" onClick={onCreate}><ImageSquareIcon data-icon="inline-start" aria-hidden="true" /> Create from image</Button>
        </div>
        <p className="text-xs text-muted-foreground">Drop a GLB, FBX, OBJ, STL, PNG or JPEG here</p>
      </div>
      <MeshStudy />
    </div>
  </div>;
}
