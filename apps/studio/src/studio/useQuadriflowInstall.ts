import { useRef, useState } from 'react';
import type { MeshHarborApi } from './api';
import type { StudioActivity } from './JobsPanel';
import { notify } from './notify';

export function useQuadriflowInstall({ api, available, onInstalled }: {
  api: MeshHarborApi;
  available: boolean;
  onInstalled: () => void;
}) {
  const [installing, setInstalling] = useState(false);
  const startedAt = useRef(0);

  async function install() {
    if (!available || installing) return;
    startedAt.current = Date.now();
    setInstalling(true);
    notify('info', 'Installing QuadriFlow.');
    try {
      await api.installQuadriflowBackend();
      onInstalled();
      notify('success', 'QuadriFlow backend installation completed.');
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'QuadriFlow backend installation failed.');
    } finally {
      setInstalling(false);
    }
  }

  const activity: StudioActivity | null = installing ? {
    title: 'Install QuadriFlow',
    stage: 'Installing and checking the backend',
    startedAt: startedAt.current,
  } : null;
  return { installing, install: () => void install(), activity };
}
