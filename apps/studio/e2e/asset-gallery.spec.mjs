import { expect } from '@playwright/test';
import { PNG } from 'pngjs';
import { test } from './studio-fixture.mjs';
import { texturedGlb } from './textured-glb.mjs';

test('Inventory captures material thumbnails and reuses them after reload', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await expect(page.locator('main')).toHaveAttribute('data-connection', 'connected');
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  const reference = new PNG({ width: 8, height: 8 });
  reference.data.fill(255);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    inventory.getByRole('button', { name: 'Open model' }).click(),
  ]);
  await chooser.setFiles([
    { name: 'painted.glb', mimeType: 'model/gltf-binary', buffer: texturedGlb() },
    { name: 'coated.glb', mimeType: 'model/gltf-binary', buffer: texturedGlb({ singleMaterial: true }) },
  ]);

  const models = inventory.getByRole('tab', { name: '3D models' });
  const images = inventory.getByRole('tab', { name: 'Images' });
  const painted = inventory.getByRole('button', { name: /^painted\.glb/ });
  const coated = inventory.getByRole('button', { name: /^coated\.glb/ });
  const photo = inventory.getByRole('button', { name: /^reference\.png/ });
  const thumbnail = card => card.locator('img[data-asset-thumbnail]');
  await expect(models).toHaveAttribute('aria-selected', 'true');
  for (const card of [painted, coated]) {
    await expect(thumbnail(card)).toHaveJSProperty('naturalWidth', 320, { timeout: 15_000 });
  }
  const colors = await thumbnail(painted).evaluate(image => {
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext('2d');
    context.drawImage(image, 0, 0);
    const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
    const counts = { red: 0, green: 0, blue: 0 };
    for (let offset = 0; offset < data.length; offset += 4) {
      const [red, green, blue] = data.subarray(offset, offset + 3);
      if (red > green * 1.5 && red > blue * 1.5) counts.red++;
      if (green > red * 1.5 && green > blue * 1.5) counts.green++;
      if (blue > red * 1.5 && blue > green * 1.5) counts.blue++;
    }
    return counts;
  });
  for (const pixels of Object.values(colors)) expect(pixels).toBeGreaterThan(100);

  const bounds = await Promise.all([painted.boundingBox(), coated.boundingBox()]);
  expect(new Set(bounds.map(card => Math.round(card.x))).size).toBe(2);
  await images.click();
  await expect(painted).toHaveCount(0);
  await expect(inventory.getByRole('button', { name: 'Open model' })).toHaveCount(0);
  const [imageChooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    inventory.getByRole('button', { name: 'Import images' }).click(),
  ]);
  await imageChooser.setFiles({ name: 'reference.png', mimeType: 'image/png', buffer: PNG.sync.write(reference) });
  await expect(thumbnail(photo)).toHaveJSProperty('naturalWidth', 320);
  await models.click();
  await expect(photo).toHaveCount(0);
  await painted.click();
  await expect(painted).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('region', { name: 'Selected asset' }).getByTitle('painted.glb')).toBeVisible();

  await page.route('**/api/v1/artifacts/**', route => route.abort());
  await page.reload();
  await expect(models).toHaveAttribute('aria-selected', 'true');
  for (const card of [painted, coated]) {
    await expect(thumbnail(card)).toHaveJSProperty('naturalWidth', 320);
  }
  await expect(photo).toHaveCount(0);
  await images.click();
  await expect(thumbnail(photo)).toHaveJSProperty('naturalWidth', 320);
  await models.click();
  await page.unroute('**/api/v1/artifacts/**');
  await painted.click();
  await expect(painted).toHaveAttribute('aria-pressed', 'true');
  const search = inventory.getByRole('searchbox', { name: 'Search assets by filename' });
  const searchGroup = inventory.locator('[data-slot="input-group"]');
  await expect(searchGroup.getByRole('searchbox')).toHaveCount(1);
  await search.fill('painted');
  await searchGroup.getByRole('button', { name: 'Search', exact: true }).click();
  await expect(painted).toBeVisible();
  await expect(coated).toHaveCount(0);
  await expect(photo).toHaveCount(0);
});

test('the Empty drop surface accepts images through the workbench', async ({ page, studioOrigin }) => {
  const image = new PNG({ width: 2, height: 2 });
  image.data.fill(255);
  await page.goto(studioOrigin);
  const workbench = page.locator('main');
  await expect(workbench).toHaveAttribute('data-connection', 'connected');
  const transfer = await page.evaluateHandle(bytes => {
    const data = new DataTransfer();
    data.items.add(new File([new Uint8Array(bytes)], 'dropped.png', { type: 'image/png' }));
    return data;
  }, Array.from(PNG.sync.write(image)));
  await workbench.dispatchEvent('dragover', { dataTransfer: transfer });
  const overlay = page.locator('[data-slot="empty"]').filter({ hasText: 'Drop a 3D model or source image here' });
  await expect(overlay).toBeVisible();
  await workbench.dispatchEvent('drop', { dataTransfer: transfer });
  await expect(overlay).toHaveCount(0);
  await expect(workbench.getByRole('region', { name: 'Selected asset' }).getByTitle('dropped.png')).toBeVisible();
});

test('cold thumbnail and viewport share one transfer, then WebGL rests until display changes', async ({ page, studioOrigin }) => {
  const responses = [];
  page.on('response', response => {
    if (response.url().includes('/api/v1/artifacts/')) responses.push(response.status());
  });
  await page.addInitScript(() => {
    window.viewportDraws = 0;
    const original = WebGL2RenderingContext.prototype.drawElements;
    WebGL2RenderingContext.prototype.drawElements = function (...args) {
      if (this.canvas.isConnected) window.viewportDraws++;
      return original.apply(this, args);
    };
  });
  await page.goto(studioOrigin);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name: 'cold.glb', mimeType: 'model/gltf-binary', buffer: texturedGlb() });
  await expect(page.locator('img[data-asset-thumbnail]')).toHaveJSProperty('naturalWidth', 320);
  await expect.poll(() => page.evaluate(() => window.viewportDraws)).toBeGreaterThan(0);
  expect(responses).toEqual([]); // Fresh import reuses the accepted local bytes.
  // Simulate an existing library opened without any cached thumbnails.
  await page.goto('about:blank');
  const fresh = await page.context().browser().newPage();
  try {
    fresh.on('response', response => {
      if (response.url().includes('/api/v1/artifacts/')) responses.push(response.status());
    });
    await fresh.goto(studioOrigin);
    await expect(fresh.locator('img[data-asset-thumbnail]')).toHaveJSProperty('naturalWidth', 320);
    await expect(fresh.getByRole('group', { name: 'Viewport controls' })).toBeVisible();
    expect(responses).toEqual([200]);
  } finally {
    await fresh.close();
  }
  await page.goto(studioOrigin);
  await expect.poll(() => page.evaluate(() => window.viewportDraws)).toBeGreaterThan(0);
  const stableFrame = () => page.evaluate(async () => {
    const before = window.viewportDraws;
    for (let i = 0; i < 8; i++) await new Promise(requestAnimationFrame);
    return before === window.viewportDraws;
  });
  await expect.poll(stableFrame).toBe(true);
  const before = await page.evaluate(() => window.viewportDraws);
  await page.getByLabel('Triangle wireframe').click();
  await expect.poll(() => page.evaluate(() => window.viewportDraws)).toBeGreaterThan(before);
  await expect.poll(stableFrame).toBe(true);
});
