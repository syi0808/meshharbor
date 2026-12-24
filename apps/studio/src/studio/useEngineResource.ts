import { useCallback, useEffect, useRef, useState, type SetStateAction } from 'react';
import { LatestRequestGuard } from './api';

// Capability endpoints can be slow or unavailable independently of the
// library. Settings can also supply a newer value during the initial read.
export function useEngineResource<T>(connected: boolean, load: () => Promise<T>) {
  const [value, setValue] = useState<T | null>(null);
  const [failed, setFailed] = useState(false);
  const guard = useRef(new LatestRequestGuard());

  const update = useCallback((next: SetStateAction<T | null>) => {
    guard.current.invalidate();
    setFailed(false);
    setValue(next);
  }, []);

  const refresh = useCallback(async () => {
    const request = guard.current.begin();
    setFailed(false);
    try {
      const next = await load();
      if (guard.current.isCurrent(request)) setValue(next);
    } catch {
      if (!guard.current.isCurrent(request)) return;
      setValue(null);
      setFailed(true);
    }
  }, [load]);

  useEffect(() => {
    const requests = guard.current;
    // Keep the last known value while the engine is away, so a short outage
    // does not reset the forms built from it. Reconnecting reads it again.
    if (connected) void refresh();
    else setFailed(false);
    return () => requests.invalidate();
  }, [connected, refresh]);

  return { value, failed, refresh, update };
}
