import { expect } from '@playwright/test';
import { test } from './studio-fixture.mjs';
import { texturedGlb } from './textured-glb.mjs';

const TOKEN = 'studio-token-for-this-test';

// Behaves like `meshharbor serve --require-auth` in front of the test engine.
async function requireToken(context) {
  const engine = { token: TOKEN, requests: [] };
  await context.route('**/api/v1/**', async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === '/api/v1/health') return route.fulfill({ json: { status: 'ok', service: 'meshharbor', auth_required: true } });
    const headers = request.headers();
    engine.requests.push({ url: request.url(), method: request.method(), authorization: headers.authorization, marker: headers['x-meshharbor-dashboard'] });
    if (headers.authorization !== `Bearer ${engine.token}`) return route.fulfill({ status: 401, json: { error: 'A valid API token is required.' } });
    return route.fallback();
  });
  return engine;
}

const connection = page => page.locator('main[data-connection]');

test('an engine without the option never shows a sign-in screen or receives a token', async ({ page, studioOrigin }) => {
  await page.addInitScript(() => localStorage.setItem('meshharbor.studio.api-token.v1', 'left-over'));
  const authorizations = [];
  page.on('request', request => authorizations.push(request.headers().authorization));
  await page.goto(studioOrigin);
  await expect(connection(page)).toHaveAttribute('data-connection', 'connected');
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await page.getByRole('button', { name: 'Connections', exact: true }).click();
  await expect(page.getByRole('main', { name: 'Connections' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Forget token' })).toHaveCount(0);
  await expect(page.getByLabel('API token')).toHaveCount(0);
  expect(authorizations.filter(Boolean)).toEqual([]);
});

test('Studio signs in with a checked token, uses it everywhere and can forget it', async ({ page, context, studioOrigin }) => {
  const engine = await requireToken(context);
  await page.goto(studioOrigin);
  const token = page.getByLabel('API token');
  const signIn = page.getByRole('button', { name: 'Sign in' });
  await expect(page.getByRole('heading', { name: 'Sign in to MeshHarbor' })).toBeVisible();
  await expect(page.getByText('MESHHARBOR_API_TOKEN')).toBeVisible();
  await expect(token).toBeFocused();
  await expect(token).toHaveAttribute('type', 'password');
  await expect(page.getByRole('group', { name: 'Model tools' })).toHaveCount(0);
  // Nothing is asked of the engine before there is a token to send.
  expect(engine.requests).toEqual([]);

  await token.fill('not-the-token');
  await signIn.click();
  await expect(page.getByRole('alert')).toHaveText('The engine did not accept this token.');
  expect(await page.evaluate(() => JSON.stringify({ ...localStorage }))).not.toContain('not-the-token');
  await token.fill('토큰');
  await signIn.click();
  await expect(page.getByRole('alert')).toHaveText('Enter the token exactly as it is saved.');

  await token.fill(` ${TOKEN} `);
  await page.keyboard.press('Enter');
  await expect(connection(page)).toHaveAttribute('data-connection', 'connected');
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'), page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name: 'panel.glb', mimeType: 'model/gltf-binary', buffer: texturedGlb() });
  await expect(page.getByRole('group', { name: 'Viewport controls' })).toBeVisible();

  // A refresh starts from the engine's copy for the viewport and thumbnail.
  engine.requests.length = 0;
  await page.reload();
  await expect(connection(page)).toHaveAttribute('data-connection', 'connected');
  await page.getByRole('complementary', { name: 'Inventory' }).getByRole('button', { name: /^panel\.glb/ }).click();
  await expect(page.getByRole('group', { name: 'Viewport controls' })).toBeVisible();
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Export selected GLB' }).click()]);
  expect(download.suggestedFilename()).toBe('panel.glb');
  expect(engine.requests.some(({ url }) => url.includes('/artifacts/'))).toBe(true);
  for (const request of engine.requests) {
    expect(request).toMatchObject({ authorization: `Bearer ${TOKEN}`, marker: 'local-ui-v1' });
    expect(request.url).not.toContain(TOKEN);
  }
  expect(page.url()).not.toContain(TOKEN);
  expect(await page.locator('html').innerHTML()).not.toContain(TOKEN);
  expect(await context.cookies()).toEqual([]);

  // Another tab shares the sign-in, and signing out reaches both.
  const other = await context.newPage();
  await other.goto(studioOrigin);
  await expect(connection(other)).toHaveAttribute('data-connection', 'connected');
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await page.getByRole('button', { name: 'Connections', exact: true }).click();
  await page.getByRole('region', { name: 'Local engine access' }).getByRole('button', { name: 'Forget token' }).click();
  await expect(token).toBeFocused();
  await expect(token).toHaveValue('');
  await expect(other.getByLabel('API token')).toBeVisible();
  expect(await page.evaluate(() => JSON.stringify({ ...localStorage }))).not.toContain(TOKEN);
  await page.reload();
  await expect(token).toBeVisible();
});

test('a token that stops working asks for the new one and keeps the workspace', async ({ page, context, studioOrigin }) => {
  const engine = await requireToken(context);
  await page.goto(studioOrigin);
  const token = page.getByLabel('API token');
  await token.fill(TOKEN);
  await page.keyboard.press('Enter');
  const tools = page.getByRole('group', { name: 'Model tools' });
  await tools.getByRole('button', { name: 'Voxel Remesh' }).click();
  engine.token = 'the-token-after-a-restart';
  // The event stream stays open here, and Studio reads only every 15 seconds beside it.
  await expect(page.getByRole('alert')).toHaveText('The engine no longer accepts the saved token. Enter the current one.', { timeout: 25_000 });
  expect(await page.evaluate(() => localStorage.getItem('meshharbor.studio.api-token.v1'))).toBeNull();
  await token.fill(engine.token);
  await page.keyboard.press('Enter');
  await expect(connection(page)).toHaveAttribute('data-connection', 'connected');
  await expect(page.getByRole('complementary', { name: 'Voxel Remesh' })).toBeVisible();
  const notifications = page.getByRole('region', { name: /Notifications/ });
  await expect(notifications).not.toContainText(TOKEN);
  await expect(notifications).not.toContainText(engine.token);
});

test('signing in explains an engine that does not answer', async ({ page, context, studioOrigin }) => {
  await requireToken(context);
  await page.goto(studioOrigin);
  await page.getByLabel('API token').fill(TOKEN);
  await page.route('**/api/v1/jobs?*', route => route.abort());
  await page.getByRole('button', { name: 'Sign in' }).click();
  await expect(page.getByRole('alert')).toHaveText('The local engine did not answer. Check that it is running and try again.');
  await expect(page.getByLabel('API token')).toHaveValue(TOKEN);
});
