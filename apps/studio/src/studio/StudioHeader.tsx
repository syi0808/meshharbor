import { GearSixIcon, ListChecksIcon, SquaresFourIcon, WarningCircleIcon } from '@phosphor-icons/react';
import type { ReactNode, Ref } from 'react';
import { Button } from '@/components/ui/button';
import { NotificationHistory } from './NotificationHistory';
import type { useWorkbenchSidebar } from './WorkbenchSidebar';

type Sidebar = ReturnType<typeof useWorkbenchSidebar>;

function PanelButton({ sidebar, panel, triggerRef, onClick, children }: {
  sidebar: Sidebar;
  panel: Sidebar['panel'];
  triggerRef: Ref<HTMLButtonElement>;
  onClick: () => void;
  children: ReactNode;
}) {
  const open = sidebar.open && sidebar.panel === panel;
  return <Button variant={open ? 'secondary' : 'ghost'} size="sm" ref={triggerRef}
    aria-expanded={open} aria-haspopup={sidebar.narrow ? 'dialog' : undefined}
    aria-controls={open ? (sidebar.narrow ? 'workbench-sidebar-drawer' : 'workbench-sidebar-dock') : undefined}
    onClick={onClick}>{children}</Button>;
}

export function StudioHeader({ sidebar, engineAway, reconnecting, settingsOpen, settingsTrigger, onReconnect, onToggleJobs, onOpenSettings }: {
  sidebar: Sidebar;
  engineAway: boolean;
  reconnecting: boolean;
  settingsOpen: boolean;
  settingsTrigger: Ref<HTMLButtonElement>;
  onReconnect: () => void;
  onToggleJobs: () => void;
  onOpenSettings: () => void;
}) {
  return <header className="z-10 flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b bg-background px-4 py-2">
    <span className="font-heading text-sm font-medium">meshharbor</span>
    {engineAway && <div className="flex items-center gap-2 text-xs" data-slot="engine-offline">
      <WarningCircleIcon className="size-4 text-destructive" aria-hidden="true" />
      <span>Engine offline</span>
      <Button variant="outline" size="sm" aria-disabled={reconnecting} onClick={() => { if (!reconnecting) onReconnect(); }}>
        {reconnecting ? 'Reconnecting…' : 'Reconnect'}
      </Button>
    </div>}
    <div className="ml-auto flex flex-wrap items-center gap-1 sm:gap-2">
      <PanelButton sidebar={sidebar} panel="inventory" triggerRef={sidebar.inventoryTriggerRef} onClick={() => sidebar.togglePanel('inventory')}>
        <SquaresFourIcon aria-hidden="true" /> Inventory
      </PanelButton>
      <PanelButton sidebar={sidebar} panel="jobs" triggerRef={sidebar.jobsTriggerRef} onClick={onToggleJobs}>
        <ListChecksIcon aria-hidden="true" /> Jobs
      </PanelButton>
      <Button variant="ghost" size="sm" ref={settingsTrigger} onClick={onOpenSettings}><GearSixIcon data-icon="inline-start" aria-hidden="true" /> Settings</Button>
      {!settingsOpen && <NotificationHistory />}
    </div>
  </header>;
}
