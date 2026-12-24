import { createContext, useContext, useEffect, useRef } from 'react';

/** Counts successful connections to the engine. */
export const EngineConnections = createContext(0);

/** Runs a failed load again once the engine is back. Loads that worked are left alone. */
export function useRetryAfterReconnect(failed: boolean, retry: () => void) {
  const connections = useContext(EngineConnections);
  const latest = useRef({ failed, retry });
  useEffect(() => { latest.current = { failed, retry }; });
  const seen = useRef(connections);
  useEffect(() => {
    if (seen.current === connections) return;
    seen.current = connections;
    if (latest.current.failed) latest.current.retry();
  }, [connections]);
}
