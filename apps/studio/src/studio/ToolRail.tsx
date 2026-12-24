import { ImageSquareIcon, SlidersHorizontalIcon } from '@phosphor-icons/react';
import { SidebarMenu, SidebarMenuButton, SidebarMenuItem } from '@/components/ui/sidebar';
import { meshOperationOptions } from './mesh-tools';
import type { Inspector } from './workbench-state';

const tools = [
  { key: 'generation' as const, label: 'New model', icon: ImageSquareIcon },
  { key: 'optimize' as const, label: 'Optimize', icon: SlidersHorizontalIcon },
  ...meshOperationOptions.map(tool => ({ key: tool.id, label: tool.label ?? tool.title, icon: tool.icon })),
];

export function ToolRail({ current, onChoose }: { current: Inspector; onChoose: (tool: Inspector) => void }) {
  return <div role="group" aria-label="Model tools" data-slot="model-tools" className="h-full overflow-y-auto">
    <SidebarMenu className="p-1.5">
      {tools.map(({ key, label, icon: Icon }) => <SidebarMenuItem key={key}>
        <SidebarMenuButton type="button" isActive={current === key} aria-label={label}
          tooltip={{ children: label, hidden: false, sideOffset: 8 }}
          className="size-9 justify-center p-0 data-active:text-primary [&_svg]:size-5"
          aria-current={current === key ? true : undefined} aria-controls="workbench-inspector"
          onClick={() => onChoose(key)}>
          <Icon aria-hidden="true" />
        </SidebarMenuButton>
      </SidebarMenuItem>)}
    </SidebarMenu>
  </div>;
}
