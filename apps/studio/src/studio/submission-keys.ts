/** How long a repeat of an accepted submission still counts as the same click. */
export const REPEAT_SUBMISSION_MS = 2_000;

/**
 * Chooses the Idempotency-Key for a submission, so that repeating it returns
 * the original job instead of starting and paying for a second one.
 *
 * The same body keeps its key while the engine has not answered, because the
 * job may exist even though the response was lost, and briefly after it was
 * accepted, which covers a double-click. Any other submission gets a new key,
 * so the same prompt can deliberately be generated again.
 */
export class SubmissionKeys {
  private readonly keys = new Map<string, { key: string; expires: number }>();
  private readonly now: () => number;

  constructor(now: () => number = () => performance.now()) {
    this.now = now;
  }

  keyFor(body: string): string {
    const known = this.keys.get(body);
    if (known && this.now() < known.expires) return known.key;
    const key = crypto.randomUUID();
    this.keys.set(body, { key, expires: Infinity });
    return key;
  }

  accepted(body: string) {
    const now = this.now();
    for (const [known, { expires }] of this.keys) if (expires <= now) this.keys.delete(known);
    const current = this.keys.get(body);
    if (current) current.expires = now + REPEAT_SUBMISSION_MS;
  }

  /** The engine answered with an error, so no job is waiting behind this key. */
  refused(body: string) {
    this.keys.delete(body);
  }
}
