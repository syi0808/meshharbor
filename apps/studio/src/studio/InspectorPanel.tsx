import type { ReactNode } from 'react';
import { Button } from '@/components/ui/button';
import { ScrollArea } from '@/components/ui/scroll-area';
import { SidebarHeader } from '@/components/ui/sidebar';
import { HelpTip } from './HelpTip';
import { meshOperationOptions } from './mesh-tools';
import type { useEngineResource } from './useEngineResource';
import type { Operation, RuntimeInfo } from './types';
import type { Inspector } from './workbench-state';

type Resource<T> = ReturnType<typeof useEngineResource<T>>;

/** The settings of the open tool, below notes on what the engine still has to report. */
export function InspectorPanel({ tool, connected, runtime, operations, footer, children }: {
  tool: Inspector;
  connected: boolean;
  runtime: Resource<RuntimeInfo>;
  operations: Resource<Operation[]>;
  footer: ReactNode;
  children: ReactNode;
}) {
  const meshTool = meshOperationOptions.find(option => option.id === tool);
  const title = meshTool?.title ?? (tool === 'generation' ? 'Generate model' : 'Optimize mesh');
  const usesModels = tool === 'generation' || tool === 'mesh.retopology_lato2';
  const needsRuntime = usesModels || tool === 'mesh.retopology';
  return <aside className="flex h-full min-h-0 min-w-0 flex-col" id="workbench-inspector" data-tool={tool}
    aria-labelledby="workbench-inspector-title">
    <SidebarHeader className="shrink-0 flex-row items-center gap-1 border-b px-4 py-2 font-heading text-sm font-medium">
      <h2 id="workbench-inspector-title" tabIndex={-1}>{title}</h2>
      {meshTool && <HelpTip label="About mesh tools">Tools create a new asset and never overwrite the original GLB.</HelpTip>}
    </SidebarHeader>
    <ScrollArea key={tool} type="auto" className="min-h-0 min-w-0 flex-1"
      viewportProps={{ tabIndex: 0, role: 'region', 'aria-label': `${title} content`, className: 'overscroll-contain [&>div]:block!' }}>
      {connected && usesModels && runtime.value?.environment?.detecting === true && <p role="status" className="p-4 text-xs">Checking local Python and uv tools…</p>}
      {connected && needsRuntime && !runtime.value && <div className="grid gap-2 p-4 text-xs" role="status">
        {runtime.failed ? <>
          Runtime status unavailable. Existing GLBs can still be opened and exported.
          <Button size="sm" variant="outline" onClick={() => void runtime.refresh()}>Retry runtime status</Button>
        </> : 'Checking runtime status…'}
      </div>}
      {connected && !operations.value && <div className="grid gap-2 p-4 text-xs" role="status">
        {operations.failed ? <>
          The list of available operations could not be loaded.
          <Button size="sm" variant="outline" onClick={() => void operations.refresh()}>Retry operations</Button>
        </> : 'Checking available operations…'}
      </div>}
      {children}
    </ScrollArea>
    {footer}
  </aside>;
}
