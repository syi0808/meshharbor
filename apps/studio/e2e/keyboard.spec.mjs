import { expect } from '@playwright/test';
import { PNG } from 'pngjs';
import { test } from './studio-fixture.mjs';
import { texturedGlb } from './textured-glb.mjs';

function changedPixels(left, right) {
  const [a, b] = [PNG.sync.read(left), PNG.sync.read(right)];
  let changed = 0;
  for (let offset = 0; offset < a.data.length; offset += 4) {
    if ([0, 1, 2].some(channel => Math.abs(a.data[offset + channel] - b.data[offset + channel]) > 16)) changed += 1;
  }
  return changed / (a.width * a.height);
}

async function openModel(page, studioOrigin) {
  await page.goto(studioOrigin);
  await expect(page.locator('main[data-connection]')).toHaveAttribute('data-connection', 'connected');
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name: 'panel.glb', mimeType: 'model/gltf-binary', buffer: texturedGlb() });
  await expect(page.getByRole('group', { name: 'Viewport controls' })).toBeVisible();
}

test('the 3D viewport orbits, pans, zooms and resets from the keyboard', async ({ page, studioOrigin }) => {
  await openModel(page, studioOrigin);
  const viewport = page.getByRole('application', { name: 'Interactive 3D model preview' });
  await expect(viewport).toHaveAccessibleDescription(/Arrow keys orbit/);
  // Reach it with Tab from the control in front of it.
  await page.getByRole('group', { name: 'Viewport controls' }).getByRole('radio', { name: 'Material view' }).focus();
  await page.keyboard.press('Shift+Tab');
  await expect(viewport).toBeFocused();
  const canvas = viewport.locator('canvas');
  // A key press schedules a frame, so let it draw before comparing pictures.
  // Toasts fade in and out above the canvas and would change them too.
  const picture = async () => {
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    return canvas.screenshot({ style: '[data-sonner-toaster] { display: none; }' });
  };
  await page.keyboard.press('Home');
  const fitted = await picture();
  for (const key of ['ArrowRight', 'ArrowUp', 'Shift+ArrowLeft', '+']) {
    await page.keyboard.press(key);
    await expect.poll(async () => changedPixels(fitted, await picture()), { message: key }).toBeGreaterThan(0.01);
    await page.keyboard.press('Home');
    await expect.poll(async () => changedPixels(fitted, await picture()), { message: `Home after ${key}` }).toBeLessThan(0.002);
  }
  // Holding an orbit key past the pole must not flip the view. Edges may still
  // move by a rounding error, so allow a few pixels to differ.
  for (let press = 0; press < 30; press++) await page.keyboard.press('ArrowDown');
  const pole = await picture();
  await page.keyboard.press('ArrowDown');
  expect(changedPixels(pole, await picture())).toBeLessThan(0.002);
  await page.keyboard.press('Tab');
  await expect(viewport).not.toBeFocused();
});

test('starting a job from the keyboard keeps focus on its button', async ({ page, studioOrigin }) => {
  await openModel(page, studioOrigin);
  const tools = page.getByRole('group', { name: 'Model tools' });
  await tools.getByRole('button', { name: 'Cleanup' }).click();
  const run = page.getByRole('button', { name: 'Run Cleanup' });
  let finish;
  const held = new Promise(resolve => { finish = resolve; });
  let submissions = 0;
  await page.route('**/api/v1/assets/*/cleanup', async route => {
    submissions += 1;
    await held;
    await route.continue();
  });
  await run.focus();
  await page.keyboard.press('Enter');
  await expect(run).toBeDisabled();
  await expect(run).toBeFocused();
  await page.keyboard.press('Enter');
  await page.keyboard.press('Space');
  finish();
  await expect(page.getByRole('region', { name: /Notifications/ }).getByText(/^Cleanup complete/)).toBeVisible();
  await expect(run).toBeFocused();
  await expect(run).toBeEnabled();
  expect(submissions).toBe(1);
});
