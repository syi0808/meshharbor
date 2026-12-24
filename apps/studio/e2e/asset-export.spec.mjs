import { expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';
import { test } from './studio-fixture.mjs';
import { texturedGlb } from './textured-glb.mjs';

test('converts a saved model to self-contained glTF without a generation job', async ({ page, studioOrigin }) => {
  const original = texturedGlb();
  const name = '모델 sample.glb';
  await page.goto(studioOrigin);
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('button', { name: 'Open model', exact: true }).click(),
  ]);
  await chooser.setFiles({ name, mimeType: 'model/gltf-binary', buffer: original });
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await expect(selected.getByTitle(name, { exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Convert & export' }).click();
  const dialog = page.getByRole('dialog', { name: 'Convert & export' });
  await expect(dialog.getByLabel('File format').locator('option')).toHaveText(['glTF', 'FBX', 'OBJ', 'STL', 'USDZ', '3MF']);
  for (const [format, hint] of [['obj', 'MTL'], ['fbx', 'roughness'], ['usdz', 'shading'], ['stl', 'geometry only'], ['3mf', 'geometry only'], ['gltf', 'material factors']]) {
    await dialog.getByLabel('File format').selectOption(format);
    await expect(dialog).toContainText(hint);
  }
  const [download, response] = await Promise.all([
    page.waitForEvent('download'),
    page.waitForResponse(response => response.url().endsWith('/exports')),
    dialog.getByRole('button', { name: 'Download glTF' }).click(),
  ]);
  expect(response.request().postDataJSON()).toEqual({ format: 'gltf' });
  expect(download.suggestedFilename()).toBe('모델 sample.gltf');
  const gltf = JSON.parse(await readFile(await download.path(), 'utf8'));
  const binary = Buffer.from(gltf.buffers[0].uri.split(',')[1], 'base64');
  expect(binary).toEqual(original.subarray(28 + original.readUInt32LE(12)).subarray(0, binary.length));
  expect(gltf.images).toHaveLength(3);
  const source = JSON.parse(original.subarray(20, 20 + original.readUInt32LE(12)));
  expect(gltf.materials).toEqual(source.materials);
  expect(gltf.textures).toEqual(source.textures);
  await expect(selected.getByTitle(name, { exact: true })).toBeVisible();
  await page.getByRole('banner').getByRole('button', { name: 'Jobs', exact: true }).click();
  await expect(page.getByRole('complementary', { name: 'Jobs' }).getByText('No finished jobs yet.')).toBeVisible();
});
