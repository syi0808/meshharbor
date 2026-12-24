import { reconnectDelay } from './reconnect-delay.ts';

/** While events arrive, polling only guards against a missed one. */
const LIVE_POLL_MS = 15_000;

/**
 * Hears from the engine that jobs, their logs or the generation queue may have
 * changed. Events carry no data: listeners read what they show again.
 */
export class EngineEvents {
  live = false;
  private readonly listeners = new Set<() => void>();

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  }

  private emit() {
    for (const listener of [...this.listeners]) listener();
  }

  /** Follow the engine until the returned function is called. */
  connect(open: (signal: AbortSignal) => Promise<ReadableStream<Uint8Array>>): () => void {
    let stopped = false;
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let request: AbortController | undefined;
    // Browsers allow six connections to one origin. Hidden tabs give theirs up.
    const hidden = () => typeof document !== 'undefined' && document.visibilityState !== 'visible';

    const follow = async () => {
      if (stopped || request || hidden()) return;
      clearTimeout(timer);
      const current = new AbortController();
      request = current;
      try {
        const reader = (await open(current.signal)).getReader();
        const decoder = new TextDecoder();
        let received = '';
        for (;;) {
          const { done, value } = await reader.read();
          if (done || current.signal.aborted) break;
          received += decoder.decode(value, { stream: true });
          const end = received.lastIndexOf('\n\n');
          if (end < 0) continue;
          // Comments keep the connection alive and mean nothing else.
          const changed = received.slice(0, end).split('\n\n').some(event => /^event:/m.test(event));
          received = received.slice(end + 2);
          if (!changed) continue;
          this.live = true;
          attempt = 0;
          this.emit();
        }
      } catch {
        // Polling continues at its normal pace and reports a lost engine.
      }
      request = undefined;
      const wasLive = this.live;
      this.live = false;
      if (stopped) return;
      timer = setTimeout(() => void follow(), reconnectDelay(attempt++));
      if (wasLive) this.emit();
    };
    const onVisibilityChange = () => {
      if (hidden()) request?.abort();
      else void follow();
    };

    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibilityChange);
    void follow();
    return () => {
      stopped = true;
      clearTimeout(timer);
      request?.abort();
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }
}

/**
 * Runs `read` now, after every engine event, and at least every `interval`
 * milliseconds while no events arrive. `read` can ask for another delay, or
 * return false to stop.
 */
export function pollEngine(events: EngineEvents, interval: number, read: () => Promise<number | false | void>) {
  let stopped = false;
  let reading = false;
  let missed = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const stop = () => {
    stopped = true;
    clearTimeout(timer);
    unsubscribe();
  };
  const run = async () => {
    if (stopped) return;
    if (reading) {
      missed = true;
      return;
    }
    clearTimeout(timer);
    reading = true;
    missed = false;
    const delay = await read().finally(() => { reading = false; });
    if (stopped) return;
    if (delay === false) stop();
    else if (missed) void run();
    else timer = setTimeout(() => void run(), delay ?? (events.live ? LIVE_POLL_MS : interval));
  };
  const unsubscribe = events.subscribe(() => void run());
  void run();
  return { run: () => void run(), stop };
}
