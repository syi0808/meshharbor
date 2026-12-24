import { useEffect, useRef } from 'react';

const FIRST_RETRY_MS = 2_000;
const MAX_RETRY_MS = 10_000;

export function reconnectDelay(attempt: number): number {
  return Math.min(MAX_RETRY_MS, FIRST_RETRY_MS * 2 ** Math.min(attempt, 8));
}

/**
 * While Studio is disconnected, ask quietly whether the engine is back and
 * reconnect when it is. A hidden tab waits until it is shown again.
 */
export function useEngineReconnect({ connected, waiting, reachable, reconnect }: {
  connected: boolean;
  waiting: boolean;
  reachable: () => Promise<boolean>;
  reconnect: () => void;
}) {
  // Survives a reconnect that fails halfway, so its retries keep backing off.
  const attempt = useRef(0);
  useEffect(() => { if (connected) attempt.current = 0; }, [connected]);

  useEffect(() => {
    if (!waiting) return;
    let stopped = false;
    let probing = false;
    let timer = 0;
    const schedule = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => void probe(), reconnectDelay(attempt.current++));
    };
    const probe = async () => {
      if (probing || document.visibilityState !== 'visible') return;
      window.clearTimeout(timer);
      probing = true;
      const back = await reachable();
      probing = false;
      if (stopped) return;
      if (back) reconnect();
      else schedule();
    };
    const onVisibilityChange = () => void probe();
    schedule();
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [reachable, reconnect, waiting]);
}
