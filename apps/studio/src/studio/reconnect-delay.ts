const FIRST_RETRY_MS = 2_000;
const MAX_RETRY_MS = 10_000;

export function reconnectDelay(attempt: number): number {
  return Math.min(MAX_RETRY_MS, FIRST_RETRY_MS * 2 ** Math.min(attempt, 8));
}
