import { ArrowDownIcon } from '@phosphor-icons/react';
import { useState, type ReactNode } from 'react';
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { cn } from '@/lib/utils';

/** Files can be dropped anywhere on the workbench. */
export function ImportDropZone({ hidden, onDrop, children }: { hidden: boolean; onDrop: (files: FileList) => void; children: ReactNode }) {
  const [dragging, setDragging] = useState(false);
  return <div className={cn('h-dvh min-w-0 flex-col overflow-hidden bg-background', hidden ? 'hidden' : 'flex')}
    onDragOver={event => {
      if (!event.dataTransfer.types.includes('Files')) return;
      event.preventDefault();
      setDragging(true);
    }} onDragLeave={event => {
      if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false);
    }} onDrop={event => {
      if (!event.dataTransfer.types.includes('Files')) return;
      event.preventDefault();
      setDragging(false);
      onDrop(event.dataTransfer.files);
    }}>
    {children}
    {dragging && <div className="pointer-events-none fixed inset-0 z-30 grid place-items-center bg-background/80 p-4">
      <Empty className="w-fit border bg-card">
        <EmptyHeader>
          <EmptyMedia variant="icon"><ArrowDownIcon className="text-primary" aria-hidden="true" /></EmptyMedia>
          <EmptyTitle>Drop a 3D model or source image here</EmptyTitle>
          <EmptyDescription>Import starts locally on your computer</EmptyDescription>
        </EmptyHeader>
      </Empty>
    </div>}
  </div>;
}
