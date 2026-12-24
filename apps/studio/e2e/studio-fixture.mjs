import { expect, test as base } from '@playwright/test';
import { fileURLToPath } from 'node:url';
import { withEmbeddedStudio } from '../../../scripts/embedded-studio-test-server.mjs';

const executable = process.platform === 'win32' ? 'meshharbor.exe' : 'meshharbor';
const binary = process.env.MESHHARBOR_BINARY ?? fileURLToPath(new URL(`../../../target/debug/${executable}`, import.meta.url));

/** For tests that fake job responses, which the engine cannot announce. */
export const withoutEngineEvents = page => page.route('**/api/v1/events', route => route.abort());

export const test = base.extend({
  studioOrigin: async ({}, use) => withEmbeddedStudio(binary, use),
  // Studio must work within the policy the engine sends with its page.
  context: async ({ context }, use) => {
    const violations = [];
    context.on('console', message => {
      if (message.text().includes('Content Security Policy')) violations.push(message.text());
    });
    await use(context);
    expect(violations).toEqual([]);
  },
});
