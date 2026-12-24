import { expect } from '@playwright/test';
import { quadriflowCube } from './quadriflow-fixture.mjs';
import { test, withoutEngineEvents } from './studio-fixture.mjs';

// A disc on a transparent background, like a rendered view of a model.
const view = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024"><circle cx="512" cy="512" r="300" fill="#888"/></svg>';

async function openTool(page, studioOrigin, { installed }) {
  await withoutEngineEvents(page);
  await page.route('**/api/v1/operations', async route => {
    const operations = await (await route.fetch({ headers: { ...route.request().headers(), origin: studioOrigin } })).json();
    for (const operation of operations) if (operation.id === 'mesh.repart') operation.implemented = installed;
    await route.fulfill({ json: operations });
  });
  await page.goto(studioOrigin);
  await expect(page.locator('main')).toHaveAttribute('data-connection', 'connected');
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name: 'cube.glb', mimeType: 'model/gltf-binary', buffer: quadriflowCube() });
  await expect(page.getByRole('region', { name: 'Selected asset' }).getByTitle('cube.glb', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Separate a part', exact: true }).click();
  return page.getByRole('complementary', { name: 'Separate a part (experimental)' });
}

test('Separate a part leads to the model setup while GeoSAM2 is missing', async ({ page, studioOrigin }) => {
  const checks = [];
  page.on('request', request => { if (request.url().includes('/repart-views')) checks.push(request.url()); });
  const tool = await openTool(page, studioOrigin, { installed: false });
  await expect(tool.getByRole('status')).toHaveText('Install GeoSAM2 to separate a part.');
  await tool.getByRole('button', { name: 'View model setup' }).click();
  await expect(page.getByRole('region', { name: 'Repart', exact: true })).toBeVisible();
  expect(checks).toEqual([]);
});

test('a part is chosen by pointing at it in a rendered view', async ({ page, studioOrigin }) => {
  let rendered = false;
  let finished = false;
  const submitted = [];
  const job = (id, operation, state) => ({
    id, operation, state, progress: state === 'queued' ? 0 : 100, parameters: {}, created_at: '1', updated_at: state === 'queued' ? '1' : '2',
    ...(state === 'failed' && { error: { message: 'No usable seed mask; try a different or more specific click.' } }),
  });
  await page.route('**/api/v1/assets/*/repart-views', route => {
    if (route.request().method() === 'POST') return route.fulfill({ status: 202, json: job('views', 'mesh.repart_views', 'queued') });
    return route.fulfill({ json: { ready: rendered, count: 12, size: 1024 } });
  });
  await page.route('**/api/v1/assets/*/repart-views/*', route => route.fulfill({ contentType: 'image/svg+xml', body: view }));
  await page.route('**/api/v1/jobs/views', route => {
    rendered = true;
    return route.fulfill({ json: job('views', 'mesh.repart_views', 'succeeded') });
  });
  await page.route('**/api/v1/assets/*/repart', route => {
    submitted.push(route.request().postDataJSON());
    return route.fulfill({ status: 202, json: job('part', 'mesh.repart', 'queued') });
  });
  await page.route('**/api/v1/jobs/part', route => route.fulfill({ json: job('part', 'mesh.repart', finished ? 'failed' : 'queued') }));

  const tool = await openTool(page, studioOrigin, { installed: true });
  await tool.getByRole('button', { name: 'Render views' }).click();
  await expect(page.getByText('Views ready. Choose a part in Separate a part.')).toBeVisible();
  const choose = tool.getByRole('button', { name: 'Choose a part' });
  await choose.click();

  const dialog = page.getByRole('dialog', { name: 'Choose a part' });
  const picture = dialog.getByRole('button', { name: /^View 1 of 12/ });
  const run = dialog.getByRole('button', { name: 'Separate part' });
  const points = dialog.locator('[data-point]');
  const status = dialog.getByRole('status');
  await expect(picture.locator('img')).toBeVisible();
  await expect(run).toBeDisabled();
  const { width, height } = await picture.boundingBox();
  const click = (x, y) => picture.click({ position: { x: width * x, y: height * y } });

  await click(0.05, 0.05);
  await expect(status).toHaveText('That point is beside the model. Click on the model.');
  await expect(points).toHaveCount(0);
  await click(0.5, 0.25);
  await expect(status).toHaveText('1 of 16 points');
  await expect(run).toBeEnabled();
  await dialog.getByRole('radio', { name: 'Leave out' }).click();
  await click(0.5, 0.75);
  await expect(dialog.locator('[data-point=exclude]')).toHaveCount(1);
  await dialog.getByRole('button', { name: 'Undo' }).click();
  await expect(points).toHaveCount(1);

  // Another view starts over. The keyboard reaches everything the pointer does.
  await dialog.getByRole('radio', { name: 'View 4', exact: true }).click();
  await expect(points).toHaveCount(0);
  await expect(run).toBeDisabled();
  await dialog.getByRole('radio', { name: 'Part', exact: true }).click();
  await page.keyboard.press('Shift+Tab');
  await page.keyboard.press('Shift+Tab');
  const fourth = dialog.getByRole('button', { name: /^View 4 of 12/ });
  await expect(fourth).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('Shift+ArrowUp');
  await page.keyboard.press('Enter');
  await dialog.getByRole('radio', { name: 'Leave out' }).click();
  const box = await fourth.boundingBox();
  await fourth.click({ position: { x: box.width / 2, y: box.height * 0.75 } });
  await run.click();
  await expect(dialog).toHaveCount(0);
  expect(submitted).toHaveLength(1);
  expect(submitted[0]).toMatchObject({ view: 3, include: [[480, 508]] });
  const [[x, y]] = submitted[0].exclude;
  expect(Math.abs(x - 512)).toBeLessThanOrEqual(4);
  expect(Math.abs(y - 768)).toBeLessThanOrEqual(4);

  // A failed run keeps the points, so they can be corrected.
  finished = true;
  await expect(page.getByText('No usable seed mask; try a different or more specific click.')).toBeVisible();
  await choose.click();
  await expect(points).toHaveCount(2);
  await dialog.getByRole('button', { name: 'Clear' }).click();
  await expect(status).toHaveText('No points yet');
});

test('a model that already has several parts says so instead of offering the views', async ({ page, studioOrigin }) => {
  await page.route('**/api/v1/assets/*/repart-views', route => route.fulfill({
    status: 422, json: { error: 'operation unavailable: A part can only be separated from a model with one mesh and one material.' },
  }));
  const tool = await openTool(page, studioOrigin, { installed: true });
  await expect(tool.getByRole('alert')).toHaveText('A part can only be separated from a model with one mesh and one material.');
  await expect(tool.getByRole('button', { name: 'Render views' })).toHaveCount(0);
});

test('views that are gone can be checked again', async ({ page, studioOrigin }) => {
  let rendered = true;
  await page.route('**/api/v1/assets/*/repart-views', route => route.fulfill({ json: { ready: rendered, count: 12, size: 1024 } }));
  await page.route('**/api/v1/assets/*/repart-views/*', route => {
    rendered = false;
    return route.fulfill({ status: 404, json: { error: 'The views of this model are not rendered yet.' } });
  });
  const tool = await openTool(page, studioOrigin, { installed: true });
  await tool.getByRole('button', { name: 'Choose a part' }).click();
  const dialog = page.getByRole('dialog', { name: 'Choose a part' });
  await expect(dialog.getByRole('alert')).toContainText('not rendered yet');
  await dialog.getByRole('button', { name: 'Check the views again' }).click();
  await expect(dialog).toHaveCount(0);
  await expect(tool.getByRole('button', { name: 'Render views' })).toBeEnabled();
});
