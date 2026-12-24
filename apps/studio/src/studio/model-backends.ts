import type { ModelBackend } from './types';

export function preferredModelBackend(backends: ModelBackend[], platform: string, isReady: (backend: ModelBackend) => boolean) {
  const preferred = platform === 'linux' ? '-cuda' : '-mlx';
  return backends.find(backend => isReady(backend) && backend.id.endsWith(preferred))
    ?? backends.find(isReady) ?? backends.find(backend => backend.installable) ?? backends[0];
}
