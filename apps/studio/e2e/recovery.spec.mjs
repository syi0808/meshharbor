import { expect } from '@playwright/test';
import { PNG } from 'pngjs';
import { test, withoutEngineEvents } from './studio-fixture.mjs';
import { texturedGlb } from './textured-glb.mjs';

function png(size) {
  const image = new PNG({ width: size, height: size });
  image.data.fill(160);
  return PNG.sync.write(image);
}

function asset(id, name, kind, body) {
  const mime_type = kind === 'mesh' ? 'model/gltf-binary' : 'image/png';
  return {
    id, name, kind, mime_type, sha256: `sha-${id}`, byte_size: body.length, created_at: '1796600000000',
    metadata: kind === 'mesh' ? { mesh_count: 1, triangles: 576, material_count: 2 } : {},
    artifacts: [{ id: `artifact_${id}`, kind: 'source', mime_type, byte_size: body.length }],
  };
}

async function library(page, items) {
  const page_ = kind => ({ json: { items: items.map(item => item.asset).filter(item => item.kind === kind), next_cursor: null } });
  await page.route('**/api/v1/models?*', route => route.fulfill(page_('mesh')));
  await page.route('**/api/v1/assets?*', route => route.request().method() === 'GET' ? route.fulfill(page_('image')) : route.fallback());
  for (const { asset: { id, mime_type }, body } of items) {
    await page.route(`**/api/v1/artifacts/artifact_${id}`, route => route.fulfill({ contentType: mime_type, body }));
  }
}

const connected = page => expect(page.locator('main[data-connection]')).toHaveAttribute('data-connection', 'connected');
const notices = page => page.getByRole('region', { name: /Notifications/ });

test('importing several files from the picker reports how many were chosen', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await connected(page);
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  await inventory.getByRole('tab', { name: 'Images' }).click();
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    inventory.getByRole('button', { name: 'Import images' }).click(),
  ]);
  await chooser.setFiles([
    { name: 'good.png', mimeType: 'image/png', buffer: png(2) },
    { name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('not a png') },
  ]);
  await expect(notices(page).getByText(/Imported 1 of 2 files\./)).toBeVisible();
});

test('an image preview never shows the previous image and can be retried', async ({ page, studioOrigin }) => {
  const first = { asset: asset('first', 'first.png', 'image', png(2)), body: png(2) };
  const second = { asset: asset('second', 'second.png', 'image', png(4)), body: png(4) };
  await library(page, [first, second]);
  let release;
  const held = new Promise(resolve => { release = resolve; });
  let broken = true;
  await page.route('**/api/v1/artifacts/artifact_second', async route => {
    if (!broken) return route.fallback();
    await held;
    return route.fulfill({ status: 500, json: { error: 'Disk unavailable.' } });
  });
  await page.goto(studioOrigin);
  await connected(page);
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  await inventory.getByRole('tab', { name: 'Images' }).click();
  await inventory.getByRole('button', { name: /^first\.png/ }).click();
  const preview = page.getByRole('region', { name: 'Selected asset' });
  await expect(preview.getByRole('img', { name: 'Preview of first.png' })).toBeVisible();

  await inventory.getByRole('button', { name: /^second\.png/ }).click();
  await expect(preview.getByTitle('second.png')).toBeVisible();
  await expect(preview.getByText('Loading image…')).toBeVisible();
  await expect(preview.getByRole('img', { name: /^Preview of/ })).toHaveCount(0);
  release();
  await expect(preview.getByText('Preview unavailable')).toBeVisible();
  await expect(preview.getByRole('img', { name: /^Preview of/ })).toHaveCount(0);

  broken = false;
  await preview.getByRole('button', { name: 'Retry preview' }).click();
  const image = preview.getByRole('img', { name: 'Preview of second.png' });
  await expect.poll(() => image.evaluate(element => element.naturalWidth)).toBe(4);
});

test('leaving the 3D viewport releases its WebGL context', async ({ page, studioOrigin }) => {
  // Browsers keep about 16 live contexts and drop the oldest, so count them
  // instead of waiting for thumbnails to start failing.
  await page.addInitScript(() => {
    const contexts = new Set();
    const getContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
      const context = getContext.call(this, type, ...rest);
      if (context && type.startsWith('webgl')) contexts.add(context);
      return context;
    };
    window.liveWebglContexts = () => [...contexts].filter(context => !context.isContextLost()).length;
  });
  const glb = texturedGlb();
  await library(page, [
    { asset: asset('model', 'model.glb', 'mesh', glb), body: glb },
    { asset: asset('photo', 'photo.png', 'image', png(2)), body: png(2) },
  ]);
  await page.goto(studioOrigin);
  await connected(page);
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  const preview = page.getByRole('region', { name: 'Selected asset' });
  for (let visit = 0; visit < 3; visit++) {
    await inventory.getByRole('tab', { name: '3D models' }).click();
    await inventory.getByRole('button', { name: /^model\.glb/ }).click();
    await expect(preview.getByLabel('Interactive 3D model preview').locator('canvas')).toBeVisible();
    await inventory.getByRole('tab', { name: 'Images' }).click();
    await inventory.getByRole('button', { name: /^photo\.png/ }).click();
    await expect(preview.getByRole('img', { name: 'Preview of photo.png' })).toBeVisible();
  }
  // Only the shared thumbnail renderer is left.
  await expect.poll(() => page.evaluate(() => window.liveWebglContexts())).toBeLessThanOrEqual(1);
});

test('a followed job that no longer exists unlocks the workspace', async ({ page, studioOrigin }) => {
  const glb = texturedGlb();
  const model = asset('model', 'model.glb', 'mesh', glb);
  await library(page, [{ asset: model, body: glb }]);
  await page.route('**/api/v1/assets/model/simplify', route => route.fulfill({ status: 202, json: {
    id: 'gone', operation: 'mesh.simplify', state: 'running', progress: 10, input_asset_id: model.id,
    created_at: String(Date.now()), updated_at: String(Date.now()),
  } }));
  // The engine itself answers for this unknown job.
  await page.goto(studioOrigin);
  await connected(page);
  await page.getByRole('complementary', { name: 'Inventory' }).getByRole('button', { name: /^model\.glb/ }).click();
  await page.getByRole('group', { name: 'Model tools' }).getByRole('button', { name: 'Optimize' }).click();
  await page.getByRole('spinbutton', { name: 'Triangle limit' }).fill('100');
  const optimize = page.getByRole('button', { name: 'Optimize mesh' });
  await optimize.click();
  await expect(notices(page).getByText('This job is no longer on the engine.')).toBeVisible();
  await expect(optimize).toBeEnabled();
  await expect(page.getByRole('spinbutton', { name: 'Triangle limit' })).toBeEnabled();
});

test('losing the engine is shown, and Studio resumes the same selection when it returns', async ({ page, studioOrigin }) => {
  await withoutEngineEvents(page);
  const glb = texturedGlb();
  const model = asset('model', 'model.glb', 'mesh', glb);
  const photo = asset('photo', 'photo.png', 'image', png(2));
  await library(page, [{ asset: model, body: glb }, { asset: photo, body: png(2) }]);
  let downloads = 0;
  page.on('request', request => { if (request.url().endsWith('artifact_model')) downloads += 1; });
  await page.goto(studioOrigin);
  await connected(page);
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  await inventory.getByRole('button', { name: /^model\.glb/ }).click();
  const preview = page.getByRole('region', { name: 'Selected asset' });
  await expect(preview.getByRole('group', { name: 'Viewport controls' })).toBeVisible();
  await expect(inventory.locator('[data-asset-thumbnail]')).toBeVisible();
  await page.getByRole('group', { name: 'Model tools' }).getByRole('button', { name: 'Optimize' }).click();
  await page.getByRole('spinbutton', { name: 'Triangle limit' }).fill('123');
  const loaded = downloads;

  await page.route('**/api/v1/**', route => route.abort());
  const offline = page.getByText('Engine offline');
  await expect(offline).toBeVisible();
  await expect(page.locator('main[data-connection]')).toHaveAttribute('data-connection', 'disconnected');
  await expect(notices(page).getByText('Connection to the local engine was lost.')).toHaveCount(1);
  await expect(page.getByRole('button', { name: 'Optimize mesh' })).toBeDisabled();
  // A preview opened during the outage fails now and loads by itself later.
  await inventory.getByRole('tab', { name: 'Images' }).click();

  await page.unroute('**/api/v1/**');
  await connected(page);
  await expect(offline).toHaveCount(0);
  await expect(notices(page).getByText('Connected to the local engine.')).toBeVisible();
  await expect(preview.getByTitle('model.glb')).toBeVisible();
  await expect(page.getByRole('spinbutton', { name: 'Triangle limit' })).toHaveValue('123');
  await expect(page.getByRole('button', { name: 'Optimize mesh' })).toBeEnabled();
  expect(downloads).toBe(loaded);
});
