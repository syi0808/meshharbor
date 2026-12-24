import { expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { PNG } from 'pngjs';
import { test, withoutEngineEvents } from './studio-fixture.mjs';
import { disconnectedPartsGlb } from './textured-glb.mjs';

function canvasPixel(image, { x, y }) {
  const offset = (image.width * y + x) * 4;
  return [...image.data.subarray(offset, offset + 3)];
}

function partCenter(image, matches) {
  let count = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < image.height - 64; y += 1) {
    for (let x = 0; x < image.width; x += 1) {
      const offset = (image.width * y + x) * 4;
      if (!matches(image.data[offset], image.data[offset + 1], image.data[offset + 2])) continue;
      count += 1;
      sumX += x;
      sumY += y;
    }
  }
  expect(count).toBeGreaterThan(10);
  return { x: Math.round(sumX / count), y: Math.round(sumY / count) };
}

test('version history load errors use a toast and leave a retry action', async ({ page, studioOrigin }) => {
  let unavailable = true;
  await page.route('**/api/v1/models/*/versions?limit=20', route => unavailable
    ? route.fulfill({ status: 503, json: { error: 'Version store unavailable.' } })
    : route.continue());
  await page.goto(studioOrigin);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name: 'panels.glb', mimeType: 'model/gltf-binary', buffer: disconnectedPartsGlb() });

  await page.getByRole('button', { name: 'Version history', exact: true }).click();
  const history = page.getByRole('dialog', { name: 'Version history' });
  const retry = history.getByRole('button', { name: 'Retry loading versions' });
  await expect(retry).toBeVisible();
  await expect(history).not.toContainText('Version store unavailable.');
  await expect(page.getByRole('region', { name: /Notifications/ }).getByText('Version store unavailable.')).toBeVisible();

  unavailable = false;
  await retry.click();
  await expect(history.getByRole('button', { name: 'Preview version 1' })).toBeVisible();
});

test('edits stay on one inventory card and restored versions survive reload', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  const selected = page.getByRole('region', { name: 'Selected asset' });
  const card = inventory.getByRole('button', { name: /^panels\.glb/ });
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    inventory.getByRole('button', { name: 'Open model' }).click(),
  ]);
  const sourceBytes = disconnectedPartsGlb();
  const upload = page.waitForResponse('**/api/v1/assets?filename=panels.glb');
  await chooser.setFiles({ name: 'panels.glb', mimeType: 'model/gltf-binary', buffer: sourceBytes });
  const sourceAsset = await (await upload).json();
  await expect(card).toBeVisible();
  await expect(selected.getByTitle('panels.glb')).toBeVisible();

  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await page.getByRole('button', { name: 'Run Cleanup' }).click();
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
  await expect(inventory.getByTitle('panels-cleaned.glb')).toHaveCount(0);
  await expect(card).toHaveCount(1);

  await page.getByRole('button', { name: 'Render optimization', exact: true }).click();
  const threshold = page.getByRole('spinbutton', { name: 'Overdraw threshold' });
  await threshold.fill('0.9');
  await expect(page.getByRole('button', { name: 'Run Render optimization' })).toBeDisabled();
  await threshold.fill('1.2');
  const renderRequest = page.waitForRequest(request => request.method() === 'POST' && request.url().endsWith('/optimize-rendering'));
  await page.getByRole('button', { name: 'Run Render optimization' }).click();
  expect((await renderRequest).postDataJSON()).toEqual({ overdraw_threshold: 1.2 });
  const optimizedName = selected.getByTitle('panels-v3-render-optimized.glb', { exact: true });
  await expect(optimizedName).toBeVisible();
  await expect(card).toHaveCount(1);

  const history = page.getByRole('dialog', { name: 'Version history' });
  const openHistory = selected.getByRole('button', { name: 'Version history' });
  const historyRow = number => history.getByRole('listitem').filter({
    has: page.getByRole('button', { name: `Preview version ${number}`, exact: true }),
  });
  await openHistory.click();
  await expect(historyRow(3)).toContainText('Current');
  await expect(historyRow(3)).toContainText('From v2');
  await expect(historyRow(2)).toContainText('Cleanup');
  await history.getByRole('button', { name: 'Preview version 1' }).click();
  await expect(selected.getByTitle('panels.glb', { exact: true })).toBeVisible();
  await openHistory.click();
  await expect(historyRow(1)).toContainText('Viewing');
  await expect(historyRow(3)).toContainText('Current');
  await history.getByRole('button', { name: 'Restore version 1' }).click();
  await expect(page.getByText('Version 1 restored. Other versions are unchanged.')).toBeVisible();
  await page.reload();
  await expect(selected.getByTitle('panels.glb', { exact: true })).toBeVisible();
  await expect(card).toHaveCount(1);
  await openHistory.click();
  await expect(historyRow(1)).toContainText('Current');
  await history.getByRole('button', { name: 'Restore version 3' }).click();
  await expect(optimizedName).toBeVisible();
  await expect(card).toHaveCount(1);

  await inventory.getByRole('button', { name: 'Filters', exact: true }).click();
  await inventory.getByRole('checkbox', { name: 'Show all mesh versions' }).check();
  await expect(inventory.getByTitle('panels-cleaned.glb', { exact: true })).toBeVisible();
  await expect(inventory.getByTitle('panels-v3-render-optimized.glb', { exact: true })).toBeVisible();
  await inventory.getByRole('button', { name: 'Find by ID' }).click();
  const id = inventory.getByLabel('Asset or artifact ID');
  await id.fill(sourceAsset.id);
  await inventory.getByRole('button', { name: 'Open asset', exact: true }).click();
  await expect(selected.getByTitle('panels.glb', { exact: true })).toBeVisible();
  const artifactId = sourceAsset.artifacts[0].id;
  await id.fill(artifactId);
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    inventory.getByRole('button', { name: 'Download artifact' }).click(),
  ]);
  expect(download.suggestedFilename()).toBe(`${artifactId}.glb`);
  expect(await readFile(await download.path())).toEqual(sourceBytes);
});

test('Studio can still highlight and isolate parts on a legacy split asset', async ({ page, studioOrigin }) => {
  const name = 'legacy-parts.glb';
  function markSeparated(asset) {
    asset.metadata.operation = 'mesh.separate_parts';
    asset.metadata.report = { output_primitives: 2, grouped_components: 0 };
  }
  // Inventory refresh and the import response describe the same stored model,
  // regardless of which one completes before the viewport module loads.
  await page.route('**/api/v1/models?*', async route => {
    const response = await route.fetch({ headers: { ...route.request().headers(), origin: studioOrigin } });
    const body = await response.json();
    for (const asset of body.items) if (asset.name === name) markSeparated(asset);
    await route.fulfill({ response, json: body });
  });
  await page.route(`**/api/v1/assets?filename=${name}`, async route => {
    const response = await route.fetch();
    const asset = await response.json();
    markSeparated(asset);
    await route.fulfill({ response, json: asset });
  });
  await page.goto(studioOrigin);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name, mimeType: 'model/gltf-binary', buffer: disconnectedPartsGlb({ separated: true }) });
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await expect(selected.getByTitle(name, { exact: true })).toBeVisible();
  const partMode = selected.getByRole('radio', { name: 'Part highlighting' });
  const canvas = selected.locator('canvas');
  await expect(partMode).toBeVisible();
  const materialFrame = await canvas.screenshot();
  await partMode.click();
  const highlight = selected.getByRole('combobox', { name: 'Highlight part' });
  const isolate = selected.getByRole('button', { name: 'Isolate selected part' });
  await expect(highlight.locator('option')).toHaveText(['All parts', 'Part 1', 'Part 2']);
  await expect(isolate).toBeDisabled();
  await expect.poll(async () => (await canvas.screenshot()).equals(materialFrame)).toBe(false);
  const bothParts = await canvas.screenshot();
  const bothColors = PNG.sync.read(await canvas.screenshot({ scale: 'css' }));
  const orange = partCenter(bothColors, (red, green, blue) => red > green * 1.2 && green > blue * 1.15);
  const blue = partCenter(bothColors, (red, green, blue) => blue > red * 1.2 && blue > green * 1.2);
  const readPixel = async point => canvasPixel(PNG.sync.read(await canvas.screenshot({ scale: 'css' })), point);
  const background = canvasPixel(bothColors, { x: 0, y: 0 });
  await canvas.click({ position: orange });
  await expect(highlight).toHaveValue('0');
  await expect.poll(async () => (await canvas.screenshot()).equals(bothParts)).toBe(false);
  await expect.poll(() => readPixel(blue)).not.toEqual(background);
  await isolate.click();
  await expect(isolate).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(() => readPixel(blue)).toEqual(background);
  await expect.poll(() => readPixel(orange)).not.toEqual(background);

  await highlight.selectOption('1');
  await expect.poll(() => readPixel(orange)).toEqual(background);
  await expect.poll(() => readPixel(blue)).not.toEqual(background);
  await canvas.click({ position: orange });
  await expect(highlight).toHaveValue('all');
  await expect(isolate).toBeDisabled();
  await expect.poll(() => readPixel(orange)).not.toEqual(background);
  await canvas.click({ position: blue });
  await expect(highlight).toHaveValue('1');
  await isolate.click();
  await selected.getByRole('radio', { name: 'Material view' }).click();
  await expect(highlight).toHaveCount(0);
  await expect.poll(() => readPixel(orange)).not.toEqual(background);

  await partMode.click();
  await highlight.selectOption('all');
  const box = await canvas.boundingBox();
  await page.mouse.move(box.x + orange.x, box.y + orange.y);
  await page.mouse.down();
  await page.mouse.move(box.x + orange.x + 24, box.y + orange.y, { steps: 3 });
  await page.mouse.move(box.x + orange.x, box.y + orange.y, { steps: 3 });
  await page.mouse.up();
  await expect(highlight).toHaveValue('all');

});

test('library labels and Trash survive a refresh without renaming the stored file', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name: 'original.glb', mimeType: 'model/gltf-binary', buffer: disconnectedPartsGlb() });
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  await expect(inventory.getByRole('button', { name: /^original.glb/ })).toBeVisible();
  const manage = inventory.getByRole('button', { name: 'Manage library' });
  await manage.click();
  const dialog = page.getByRole('dialog', { name: 'Manage library' });
  await dialog.getByLabel('Model name').fill('새 이름 École');
  await dialog.getByRole('button', { name: 'Rename' }).click();
  await expect(dialog.getByRole('button', { name: 'Rename' })).toBeDisabled();
  await dialog.getByRole('button', { name: 'Move to Trash' }).click();
  await expect(dialog.getByText('Trash (1)')).toBeVisible();
  await page.reload();
  await manage.click();
  await expect(dialog).toContainText('새 이름');
  await dialog.getByRole('button', { name: 'Restore' }).click();
  await expect(dialog.getByText('Trash (0)')).toBeVisible();
  await page.keyboard.press('Escape');
  const renamed = inventory.getByRole('button', { name: /^새 이름 École/ });
  await expect(renamed).toBeVisible();
  const search = inventory.getByRole('searchbox', { name: 'Search assets by filename' });
  await search.fill('ecole');
  await search.press('Enter');
  await expect(renamed).toHaveCount(0);
  await search.fill('école');
  await search.press('Enter');
  await expect(renamed).toBeVisible();
  await inventory.getByRole('button', { name: 'Filters · Active', exact: true }).click();
  await inventory.getByRole('button', { name: 'Clear filters' }).click();
  await inventory.getByRole('checkbox', { name: 'Show all mesh versions' }).check();
  await expect(inventory.getByRole('button', { name: /^original.glb/ })).toBeVisible();
});

test('Trash identifies the retained model that still needs a reference image', async ({ page, studioOrigin }) => {
  await page.route('**/api/v1/library', route => route.fulfill({ json: {
    stored_bytes: 1024, trash_bytes: 256, trash_count: 1, pending_deletions: 2, next_cursor: null,
    trash: [{ id: 'side', name: 'side.png', kind: 'image', versions: 1, required_by: 'Desk' }],
  } }));
  await page.goto(studioOrigin);
  await page.getByRole('button', { name: 'Manage library' }).click();
  const dialog = page.getByRole('dialog', { name: 'Manage library' });
  await expect(dialog).toContainText('side.png');
  await expect(dialog).toContainText('Required by Desk');
  await expect(dialog).toContainText('Pending file deletions: 2');
  await expect(dialog.getByRole('button', { name: 'Restore' })).toBeEnabled();
  await expect(dialog.getByRole('button', { name: 'Empty Trash' })).toBeDisabled();
});

test('emptying Trash deletes its models for good after a confirmation and keeps the rest', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await openPanels(page, 'kept.glb');
  await openPanels(page, 'panels.glb');
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  const manage = page.getByRole('button', { name: 'Manage library' });
  const dialog = page.getByRole('dialog', { name: 'Manage library' });
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await page.getByRole('button', { name: 'Run Cleanup' }).click();
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
  await manage.click();
  await dialog.getByRole('button', { name: 'Move to Trash' }).click();
  await expect(dialog.getByText('Trash (1)')).toBeVisible();

  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: 'Jobs', exact: true }).click();
  await page.getByRole('button', { name: 'View result' }).click();
  await expect(selected.getByText(/This model is in Trash/)).toBeVisible();
  await page.getByRole('button', { name: 'Inventory', exact: true }).click();

  await manage.click();
  await dialog.getByRole('button', { name: 'Empty Trash' }).click();
  const confirm = page.getByRole('alertdialog', { name: 'Permanently delete 1 item?' });
  await confirm.getByRole('button', { name: 'Keep items' }).click();
  await expect(dialog.getByText('Trash (1)')).toBeVisible();
  await dialog.getByRole('button', { name: 'Empty Trash' }).click();
  await confirm.getByRole('button', { name: 'Delete permanently' }).click();
  await expect(dialog.getByText('Trash (0)')).toBeVisible();
  await expect(dialog.getByRole('button', { name: 'Empty Trash' })).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(selected).toHaveCount(0);
  await inventory.getByRole('button', { name: /^kept\.glb/ }).click();
  await expect(selected.getByTitle('kept.glb')).toBeVisible();
  await expect(selected.getByRole('group', { name: 'Viewport controls' })).toBeVisible();
});

test('animated GLBs stay exportable but cannot start static mesh edits', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  const buffer = disconnectedPartsGlb({ animated: true });
  await chooser.setFiles({ name: 'moving.glb', mimeType: 'model/gltf-binary', buffer });
  await expect(page.getByRole('region', { name: 'Selected asset' }).getByTitle('moving.glb')).toBeVisible();
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await expect(page.getByText(/This GLB is animated.*static GLB/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Run Cleanup' })).toBeDisabled();
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export selected GLB' }).click(),
  ]);
  expect(await readFile(await download.path())).toEqual(buffer);
});

async function openPanels(page, name) {
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name, mimeType: 'model/gltf-binary', buffer: disconnectedPartsGlb() });
  await expect(page.getByRole('region', { name: 'Selected asset' }).getByTitle(name)).toBeVisible();
}

test('a missing result unlocks the workspace and View result retries without another edit', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await openPanels(page, 'panels.glb');
  let missing = true;
  let reads = 0;
  let edits = 0;
  page.on('request', request => {
    if (request.method() === 'POST' && request.url().endsWith('/cleanup')) edits++;
  });
  await page.route('**/api/v1/assets/asset_*', route => {
    reads++;
    return missing ? route.fulfill({ status: 404, json: { error: 'Missing model' } }) : route.continue();
  });
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await page.getByRole('button', { name: 'Run Cleanup' }).click();
  await expect(page.getByText(/Job complete, but the model could not be opened/)).toBeVisible();
  await expect(page.getByRole('button', { name: 'Manage library' })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Run Cleanup' })).toBeEnabled();
  await page.waitForResponse('**/api/v1/jobs?limit=20&include_active=true');
  expect(reads).toBe(1);
  missing = false;
  await page.getByRole('button', { name: 'Jobs', exact: true }).click();
  await page.getByRole('button', { name: 'View result' }).click();
  await expect(page.getByRole('region', { name: 'Selected asset' }).getByTitle('panels-cleaned.glb')).toBeVisible();
  expect(reads).toBe(2);
  expect(edits).toBe(1);
});

test('a transient result read cannot override a later model selection', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await openPanels(page, 'other.glb');
  await openPanels(page, 'panels.glb');
  const release = Promise.withResolvers();
  let reads = 0;
  await page.route('**/api/v1/assets/asset_*', async route => {
    if (++reads === 1) return route.fulfill({ status: 503, json: { error: 'Try later' } });
    await release.promise;
    return route.continue();
  });
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await page.getByRole('button', { name: 'Run Cleanup' }).click();
  await expect.poll(() => reads).toBe(2);
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await page.getByRole('complementary', { name: 'Inventory' }).getByRole('button', { name: /^other\.glb/ }).click();
  await expect(selected.getByTitle('other.glb')).toBeVisible();
  const result = page.waitForResponse('**/api/v1/assets/asset_*');
  release.resolve();
  await (await result).finished();
  await page.waitForResponse('**/api/v1/jobs?limit=20&include_active=true');
  await expect(selected.getByTitle('other.glb')).toBeVisible();
  expect(reads).toBe(2);
});

test('a slow or failed runtime does not block the local inventory, edits or export', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await openPanels(page, 'panels.glb');
  const release = Promise.withResolvers();
  let failed = true;
  await page.route('**/api/v1/runtime', async route => {
    await release.promise;
    return failed ? route.fulfill({ status: 503, json: { error: 'Status unavailable' } }) : route.continue();
  });
  await page.reload();
  await expect(page.locator('main')).toHaveAttribute('data-connection', 'connected');
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await expect(selected.getByTitle('panels.glb')).toBeVisible();
  await expect(page.getByText('Checking runtime status…')).toBeVisible();
  release.resolve();
  const retry = page.getByRole('button', { name: 'Retry runtime status' });
  await expect(retry).toBeVisible();
  await expect(page.getByRole('button', { name: 'Generate 3D' })).toHaveCount(0);
  const inventory = page.getByRole('complementary', { name: 'Inventory' });
  await expect(inventory.getByRole('button', { name: 'Manage library' })).toBeEnabled();
  await inventory.getByRole('button', { name: /^panels\.glb/ }).click();
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export selected GLB' }).click(),
  ]);
  expect(await readFile(await download.path())).toEqual(disconnectedPartsGlb());
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await page.getByRole('button', { name: 'Run Cleanup' }).click();
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
  await page.getByRole('button', { name: 'New model', exact: true }).click();
  failed = false;
  const response = page.waitForResponse('**/api/v1/runtime');
  await retry.click();
  expect((await response).ok()).toBeTruthy();
  await expect(retry).toHaveCount(0);
  await expect(page.getByText('Checking runtime status…')).toHaveCount(0);
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
});

test('operation and job outages recover independently without resetting the selected model', async ({ page, studioOrigin }) => {
  await withoutEngineEvents(page);
  let offline = true;
  const unavailable = { status: 503, json: { error: 'Temporarily unavailable' } };
  const old = {
    id: 'old', operation: 'mesh.cleanup', state: 'succeeded', progress: 100,
    created_at: '1000', updated_at: '2000', input_asset_name: 'old.glb', result: { asset_id: 'old_result' },
  };
  let staleReads = 0;
  await page.route('**/api/v1/assets/old_result', route => { staleReads++; return route.fulfill(unavailable); });
  await page.route('**/api/v1/operations', route => offline ? route.fulfill(unavailable) : route.continue());
  await page.route('**/api/v1/jobs?limit=20&include_active=true', route => route.fulfill(offline ? unavailable : { json: [old] }));
  await page.goto(studioOrigin);
  await expect(page.getByRole('button', { name: 'Retry operations' })).toBeVisible();
  await openPanels(page, 'panels.glb');
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  const run = page.getByRole('button', { name: 'Run Cleanup' });
  await expect(run).toBeDisabled();
  await page.getByRole('button', { name: 'Jobs', exact: true }).click();
  await expect(page.getByText('Job updates unavailable. Retrying automatically.')).toBeVisible();
  offline = false;
  await page.getByRole('button', { name: 'Retry operations' }).click();
  await expect(run).toBeEnabled();
  await expect(page.getByRole('region', { name: 'History' }).getByText('old.glb')).toBeVisible();
  await expect(page.getByText('Job updates unavailable. Retrying automatically.')).toHaveCount(0);
  await expect(page.getByRole('region', { name: 'Selected asset' }).getByTitle('panels.glb')).toBeVisible();
  expect(staleReads).toBe(0);
});

test('a result reopened from Trash allows preview and export but no edits until restored', async ({ page, studioOrigin }) => {
  await page.goto(studioOrigin);
  await openPanels(page, 'panels.glb');
  const selected = page.getByRole('region', { name: 'Selected asset' });
  const run = page.getByRole('button', { name: 'Run Cleanup' });
  const manage = page.getByRole('button', { name: 'Manage library' });
  const dialog = page.getByRole('dialog', { name: 'Manage library' });
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await run.click();
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
  await manage.click();
  await dialog.getByRole('button', { name: 'Move to Trash' }).click();
  await expect(dialog.getByText('Trash (1)')).toBeVisible();
  await page.keyboard.press('Escape');

  await page.getByRole('button', { name: 'Jobs', exact: true }).click();
  await page.getByRole('button', { name: 'View result' }).click();
  await expect(selected.getByText(/This model is in Trash/)).toBeVisible();
  await expect(run).toBeDisabled();
  await expect(selected.getByRole('button', { name: 'Export selected GLB' })).toBeEnabled();
  await selected.getByRole('button', { name: 'Version history' }).click();
  await expect(page.getByRole('button', { name: 'Preview version 1' })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Restore version 1' })).toHaveCount(0);
  await page.keyboard.press('Escape');

  await page.getByRole('button', { name: 'Inventory', exact: true }).click();
  await manage.click();
  await dialog.getByRole('button', { name: 'Restore', exact: true }).click();
  await expect(dialog.getByText('Trash (0)')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(selected.getByText(/This model is in Trash/)).toHaveCount(0);
  await expect(run).toBeEnabled();
});

test('Jobs list completes a tracked edit when the detail endpoint stays unavailable', async ({ page, studioOrigin }) => {
  let attempts = 0;
  let resultReads = 0;
  await page.route('**/api/v1/jobs/job_*', route => {
    attempts++;
    return route.fulfill({ status: 503, json: { error: 'Detail unavailable.' } });
  });
  await page.route('**/api/v1/jobs?*', route => attempts ? route.continue() : route.fulfill({ json: [] }));
  await page.goto(studioOrigin);
  await openPanels(page, 'panels.glb');
  await page.route('**/api/v1/assets/asset_*', route => {
    resultReads++;
    return route.continue();
  });
  await page.getByRole('button', { name: 'Cleanup', exact: true }).click();
  await page.getByRole('button', { name: 'Run Cleanup' }).click();
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
  expect(attempts).toBeGreaterThan(0);
  await expect(page.getByRole('button', { name: 'Run Cleanup' })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Manage library' })).toBeEnabled();
  await page.waitForResponse('**/api/v1/jobs?limit=20&include_active=true');
  expect(resultReads).toBe(1);

  await page.getByRole('tab', { name: 'Original', exact: true }).click();
  await expect(selected.getByTitle('panels.glb')).toBeVisible();
  await page.getByRole('button', { name: 'Jobs', exact: true }).click();
  await page.getByRole('button', { name: 'View result' }).click();
  await expect(selected.getByTitle('panels-cleaned.glb')).toBeVisible();
});
