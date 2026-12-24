import { useEffect, useRef, useState } from 'react';
import { settingsSectionFromPath, type SettingsSection } from './SettingsPage';
import type { useWorkbenchSidebar } from './WorkbenchSidebar';

export function jobsFromLocation() {
  return window.location.pathname === '/jobs'
    ? { jobId: new URLSearchParams(window.location.search).get('job') }
    : null;
}

/** The Settings page and the job that the address bar can point to. */
export function useStudioRoute(sidebar: ReturnType<typeof useWorkbenchSidebar>) {
  const [settingsSection, setSettingsSection] = useState(() => settingsSectionFromPath(window.location.pathname));
  const [settingsBackend, setSettingsBackend] = useState<string | null>(null);
  const [focusedJobId, setFocusedJobId] = useState(() => jobsFromLocation()?.jobId ?? null);
  const settingsTrigger = useRef<HTMLButtonElement>(null);
  const { showPanel } = sidebar;
  useEffect(() => {
    function onPopState() {
      setSettingsSection(settingsSectionFromPath(window.location.pathname));
      const jobs = jobsFromLocation();
      if (jobs) showPanel('jobs');
      setFocusedJobId(jobs?.jobId ?? null);
    }
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, [showPanel]);

  return {
    settingsSection, settingsBackend, settingsTrigger, focusedJobId, setFocusedJobId,
    openSettings(section: SettingsSection, backendId?: string) {
      setSettingsBackend(backendId ?? null);
      if (sidebar.narrow && sidebar.open) sidebar.setOpen(false);
      const path = `/settings/${section}`;
      if (window.location.pathname !== path) window.history.pushState(null, '', path);
      setSettingsSection(section);
    },
    closeSettings() {
      window.history.pushState(null, '', '/');
      setSettingsSection(null);
      requestAnimationFrame(() => settingsTrigger.current?.focus());
    },
    openJobs(jobId?: string) {
      if (settingsSection) {
        window.history.pushState(null, '', '/');
        setSettingsSection(null);
      }
      setFocusedJobId(jobId ?? null);
      sidebar.showPanel('jobs');
    },
  };
}
