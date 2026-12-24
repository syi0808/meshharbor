import { useCallback, useEffect, useRef, useState } from 'react';
import { isUnauthorizedResponse, LatestRequestGuard, type MeshHarborApi } from './api';
import { API_TOKEN_KEY, forgetApiToken, loadApiToken } from './api-token';
import { EngineEvents } from './engine-events';
import { notify } from './notify';
import { useEngineReconnect } from './useEngineReconnect';

export type Connection = 'disconnected' | 'connecting' | 'connected' | 'signed-out';

/** Whether the engine answers, and its event stream while it does. */
export function useEngineConnection(api: MeshHarborApi) {
  const [connection, setConnection] = useState<Connection>('disconnected');
  const connectionRef = useRef(connection);
  const update = useCallback((next: Connection) => {
    connectionRef.current = next;
    setConnection(next);
  }, []);
  // Set from the first failure until the engine answers again, including while reconnecting.
  const [away, setAway] = useState(false);
  const [events] = useState(() => new EngineEvents());
  useEffect(() => connection === 'connected' ? events.connect(signal => api.events(signal)) : undefined, [api, connection, events]);

  // Called when a poll fails. One endpoint may be unavailable while the engine
  // is fine, so only an unanswered health check counts as a lost connection.
  const checkLost = useCallback(async () => {
    if (await api.reachable()) return false;
    if (connectionRef.current === 'connected') {
      update('disconnected');
      setAway(true);
      notify('error', 'Connection to the local engine was lost.', 'Studio reconnects when the engine is running again. Your selection and settings are kept.');
    }
    return true;
  }, [api, update]);

  return { connection, connected: connection === 'connected', connectionRef, update, away, setAway, events, checkLost };
}

/**
 * Connects to the engine, signs in if it asks for a token, and connects again
 * after an outage. The callbacks must be stable: a new one starts over.
 */
export function useEngineSession({ api, engine, onStart, load, onSettled }: {
  api: MeshHarborApi;
  engine: ReturnType<typeof useEngineConnection>;
  onStart: () => void;
  /** Reads what the first screen needs. The function it returns shows it. */
  load: () => Promise<() => void>;
  onSettled: () => void;
}) {
  const { connection, connectionRef, update, away, setAway } = engine;
  const guard = useRef(new LatestRequestGuard());
  const [authRequired, setAuthRequired] = useState(false);
  const [tokenExpired, setTokenExpired] = useState(false);
  const [connections, setConnections] = useState(0);

  const connect = useCallback(async ({ announce = false, automatic = false, tokenRefused = false } = {}) => {
    const request = guard.current.begin();
    onStart();
    update('connecting');
    const hadToken = loadApiToken() !== null;
    const signOut = (refused: boolean) => {
      onSettled();
      setAway(false);
      setTokenExpired(refused);
      update('signed-out');
    };
    try {
      const health = await api.health();
      if (!guard.current.isCurrent(request)) return;
      setAuthRequired(health.auth_required === true);
      if (health.auth_required && !hadToken) return signOut(tokenRefused);
      const show = await load();
      if (!guard.current.isCurrent(request)) return;
      show();
      onSettled();
      update('connected');
      setAway(false);
      setConnections(count => count + 1);
      if (announce) notify('success', 'Connected to the local engine.');
    } catch (cause) {
      if (!guard.current.isCurrent(request)) return;
      if (isUnauthorizedResponse(cause) && hadToken) return signOut(true);
      onSettled();
      update('disconnected');
      setAway(true);
      const message = cause instanceof Error ? cause.message : 'Could not connect to MeshHarbor.';
      if (!automatic) notify('error', 'Could not connect to the local engine.', message);
    }
  }, [api, load, onSettled, onStart, setAway, update]);

  useEffect(() => {
    const requests = guard.current;
    void connect();
    return () => requests.invalidate();
  }, [connect]);
  useEffect(() => {
    let checking = false;
    // The token expired or was refused, or the engine restarted and now needs one.
    api.onUnauthorized = tokenRefused => {
      if (checking || connectionRef.current !== 'connected') return;
      checking = true;
      void api.health().then(health => {
        if (health.auth_required && connectionRef.current === 'connected') void connect({ tokenRefused });
      }, () => undefined).finally(() => { checking = false; });
    };
    // Follow signing in or out in another tab.
    const onStorage = (event: StorageEvent) => {
      if (event.key !== API_TOKEN_KEY && event.key !== null) return;
      const token = loadApiToken();
      if (authRequired && (connectionRef.current === 'signed-out' ? token : connectionRef.current === 'connected' && !token)) void connect();
    };
    window.addEventListener('storage', onStorage);
    return () => {
      api.onUnauthorized = null;
      window.removeEventListener('storage', onStorage);
    };
  }, [api, authRequired, connect, connectionRef]);

  useEngineReconnect({
    connected: connection === 'connected',
    waiting: connection === 'disconnected' && away,
    reachable: useCallback(() => api.reachable(), [api]),
    reconnect: useCallback(() => void connect({ announce: true, automatic: true }), [connect]),
  });

  return {
    authRequired, tokenExpired, connections,
    connect: () => void connect(),
    reconnect: () => void connect({ announce: true }),
    forgetToken() {
      forgetApiToken();
      notify('info', 'API token forgotten.');
      void connect();
    },
  };
}
