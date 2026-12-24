import { readFile } from 'node:fs/promises';
import { expect } from '@playwright/test';
import { PNG } from 'pngjs';
import { backend, catalogModel, runtimeReport } from './runtime-fixture.mjs';
import { test, withoutEngineEvents } from './studio-fixture.mjs';
import { texturedGlb } from './textured-glb.mjs';

const png = shade => {
  const image = new PNG({ width: 2, height: 2 });
  image.data.fill(shade);
  return PNG.sync.write(image);
};

const solid = (shade, size) => {
  const image = new PNG({ width: size, height: size });
  image.data.fill(shade);
  for (let index = 3; index < image.data.length; index += 4) image.data[index] = 255;
  return PNG.sync.write(image);
};

async function mockModels(page) {
  const profile = (id, generation) => backend(id, {
    ready: true, optional_packages: ['multiview'], installed_packages: ['multiview'], generation: { id, ...generation },
  });
  await page.route('**/api/v1/runtime', route => route.fulfill({ json: runtimeReport({
    model_catalog: ['words', 'views'].map(id => catalogModel(id, id, [id])),
    model_backends: [
      profile('words', { input_modes: ['image', 'text'], parameters: [{ id: 'seed', kind: 'integer', label: 'Seed', min: 0, default: 42 }] }),
      profile('views', { view_modes: ['single', 'four', 'custom'], max_views: 8, parameters: [] }),
    ],
  }) }));
  await page.route('**/api/v1/operations', route => route.fulfill({ json: [{ id: 'model.generate', implemented: true }] }));
}

function mockGeneration(page, submissions, answer) {
  return page.route('**/api/v1/generation', route => {
    const key = route.request().headers()['idempotency-key'];
    const prompt = route.request().postDataJSON().input.prompt;
    submissions.push({ key, prompt });
    if (answer?.(submissions.length) === 'lost') return route.abort();
    // The real engine answers a repeated key with the job it already created.
    return route.fulfill({ status: 202, json: {
      id: `job-${key}`, operation: 'model.generate', state: 'queued', progress: 0, parameters: { input_mode: 'text' },
      input_asset_id: null, created_at: String(Date.now()), updated_at: String(Date.now()),
    } });
  });
}

async function openTextForm(page, studioOrigin) {
  await page.goto(studioOrigin);
  const form = page.getByRole('complementary', { name: 'Generate model' });
  await form.getByLabel('Generation model', { exact: true }).selectOption('words');
  await form.getByLabel('Input type').selectOption('text');
  await form.getByLabel('Text prompt').fill('A cup');
  return { form, submit: form.getByRole('button', { name: 'Generate 3D' }) };
}

test('a double-click submits one generation, and the same prompt can be generated again later', async ({ page, studioOrigin }) => {
  await mockModels(page);
  const submissions = [];
  await mockGeneration(page, submissions);
  const { form, submit } = await openTextForm(page, studioOrigin);
  await submit.dblclick();
  await expect(submit).toBeDisabled();
  await expect(submit).toBeEnabled({ timeout: 10_000 });
  expect(submissions).toHaveLength(1);

  await submit.click();
  await expect.poll(() => submissions.length).toBe(2);
  expect(submissions[1].key).not.toBe(submissions[0].key);

  // The guard is for repeats only. A changed prompt can go out at once.
  await form.getByLabel('Text prompt').fill('A bowl');
  await expect(submit).toBeEnabled({ timeout: 1_000 });
  await submit.click();
  await expect.poll(() => submissions.length).toBe(3);
  expect(submissions[2].prompt).toBe('A bowl');
  expect(new Set(submissions.map(({ key }) => key)).size).toBe(3);
});

test('retrying a generation whose response was lost reuses its key', async ({ page, studioOrigin }) => {
  await mockModels(page);
  const submissions = [];
  await mockGeneration(page, submissions, count => count === 1 ? 'lost' : 'accepted');
  const { submit } = await openTextForm(page, studioOrigin);
  await submit.click();
  await expect.poll(() => submissions.length).toBe(1);
  await expect(submit).toBeEnabled();
  await submit.click();
  await expect(page.getByRole('region', { name: /Notifications/ }).getByText('Text-to-3D generation queued.')).toBeVisible();
  expect(submissions[1].key).toBe(submissions[0].key);
  expect(submissions[0].key).toMatch(/^[0-9a-f-]{36}$/);
});

test('the generation form survives a refresh and keeps only asset IDs', async ({ page, studioOrigin }) => {
  await mockModels(page);
  const { form } = await openTextForm(page, studioOrigin);
  await form.getByLabel('Seed', { exact: true }).fill('17');
  await page.reload();
  await expect(form.getByLabel('Text prompt')).toHaveValue('A cup');
  await expect(form.getByLabel('Seed', { exact: true })).toHaveValue('17');

  await form.getByLabel('Generation model', { exact: true }).selectOption('views');
  await form.getByLabel('View mode').selectOption('custom');
  const uploads = [];
  page.on('response', async response => {
    if (response.request().method() === 'POST' && response.url().includes('/api/v1/assets?')) uploads.push(await response.json());
  });
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'), form.getByRole('button', { name: 'Choose multiple images' }).click(),
  ]);
  await chooser.setFiles(['front', 'side'].map((name, index) => ({ name: `${name}.png`, mimeType: 'image/png', buffer: png(90 + index) })));
  const front = form.getByRole('img', { name: 'Reference preview: front.png' });
  const side = form.getByRole('img', { name: 'Reference preview: side.png' });
  await expect(side).toBeVisible();
  await form.getByRole('group', { name: 'View 2', exact: true }).getByLabel('Distance').fill('4.5');

  const stored = await page.evaluate(() => JSON.stringify({ ...sessionStorage }));
  expect(stored).toContain(uploads[0].id);
  expect(stored).not.toContain('front.png');
  expect(stored).not.toContain(uploads[0].sha256);
  expect(await page.evaluate(() => JSON.stringify({ ...localStorage }))).not.toContain('A cup');

  await page.reload();
  await expect(front).toBeVisible();
  await expect(side).toBeVisible();
  await expect(form.getByRole('group', { name: 'View 2', exact: true }).getByLabel('Distance')).toHaveValue('4.5');
  await expect(form.getByRole('button', { name: 'Generate 3D' })).toBeEnabled();

  // An image that is gone leaves an empty slot instead of an ID that fails later.
  await page.route(`**/api/v1/assets/${uploads[1].id}`, route => route.fulfill({ status: 404, json: { error: 'Not found.' } }));
  await page.reload();
  await expect(front).toBeVisible();
  await expect(form.getByRole('button', { name: 'Choose reference: View 2' })).toBeVisible();
  await expect(form.getByRole('button', { name: 'Generate 3D' })).toBeDisabled();

  // Another tab starts with an empty form.
  const other = await page.context().newPage();
  await mockModels(other);
  await other.goto(studioOrigin);
  await expect(other.getByRole('complementary', { name: 'Generate model' }).getByLabel('Generation model', { exact: true })).toHaveValue('words');
  await expect(other.getByRole('complementary', { name: 'Generate model' }).getByLabel('Input type')).toHaveValue('image');
});

test('several models can be compared as they finish, and one of them kept', async ({ page, studioOrigin }) => {
  await withoutEngineEvents(page);
  await mockModels(page);
  const upload = async name => {
    const response = await page.request.post(`${studioOrigin}/api/v1/assets?filename=${name}`, {
      data: texturedGlb(), headers: { 'Content-Type': 'model/gltf-binary', 'X-MeshHarbor-Dashboard': 'local-ui-v1', Origin: studioOrigin },
    });
    expect(response.ok()).toBe(true);
    return response.json();
  };
  const models = [await upload('first.glb'), await upload('second.glb')];
  const jobs = [42, 142, 242].map((seed, index) => ({
    id: `variant-${index}`, operation: 'model.generate', state: 'queued', progress: 0, input_asset_id: null,
    parameters: { input_mode: 'text', batch_id: 'batch', seed }, result: null, stage: null, stage_progress: null, remaining_ms: null,
    created_at: String(1_796_600_000_000 + index), updated_at: String(1_796_600_000_000 + index),
  }));
  let submitted = false;
  const cancelled = [];
  await page.route('**/api/v1/jobs?limit=20&include_active=true', route => route.fulfill({ json: submitted ? jobs : [] }));
  for (const job of jobs) {
    await page.route(`**/api/v1/jobs/${job.id}`, route => route.fulfill({ json: job }));
    await page.route(`**/api/v1/jobs/${job.id}/cancel`, route => {
      cancelled.push(job.id);
      Object.assign(job, { state: 'cancelled' });
      return route.fulfill({ json: job });
    });
  }
  await page.route('**/api/v1/generation/variants', route => {
    expect(route.request().postDataJSON()).toEqual({
      input: { kind: 'text', prompt: 'A cup' }, parameters: { backend_id: 'words', seed: 42 }, count: 3,
    });
    submitted = true;
    return route.fulfill({ status: 202, json: jobs });
  });

  const { form } = await openTextForm(page, studioOrigin);
  await form.getByLabel('Number of models').selectOption('3');
  await form.getByRole('button', { name: 'Generate 3 models' }).click();
  await expect(page.getByRole('region', { name: /Notifications/ }).getByText('Generating 3 models, one after another.')).toBeVisible();
  const variants = page.getByRole('group', { name: 'Variants' });
  await expect(variants.getByRole('radio', { name: 'Seed 42: Queued' })).toBeChecked();
  await expect(variants.getByRole('button', { name: 'Keep only this one' })).toHaveCount(0);

  jobs.slice(0, 2).forEach((job, index) => Object.assign(job, { state: 'succeeded', progress: 100, result: { asset_id: models[index].id } }));
  Object.assign(jobs[2], { state: 'running', stage: 'shape_hr', stage_progress: { done: 3, total: 12 }, remaining_ms: 130_000 });
  const second = variants.getByRole('radio', { name: 'Seed 142: Complete' });
  await second.click();
  const selected = page.getByRole('region', { name: 'Selected asset' });
  await expect(selected.getByTitle('second.glb')).toBeVisible();
  await page.getByRole('banner').getByRole('button', { name: 'Jobs' }).click();
  const activity = page.getByRole('complementary', { name: 'Jobs' });
  await expect(activity.getByText('About 2 min left')).toBeVisible();
  await expect(activity.getByText('Seed 242', { exact: true })).toBeVisible();

  await variants.getByRole('button', { name: 'Keep only this one' }).click();
  await expect(page.getByRole('region', { name: /Notifications/ }).getByText('Kept this model.')).toBeVisible();
  await expect(variants).toHaveCount(0);
  await expect(selected.getByTitle('second.glb')).toBeVisible();
  expect(cancelled).toEqual(['variant-2']);
  const state = async id => (await page.request.get(`${studioOrigin}/api/v1/assets/${id}`, {
    headers: { 'X-MeshHarbor-Dashboard': 'local-ui-v1', 'Sec-Fetch-Site': 'same-origin', Origin: studioOrigin },
  })).json();
  expect((await state(models[0].id)).trashed).toBe(true);
  expect((await state(models[1].id)).trashed).toBe(false);
});

test('the background of a reference is removed in place and the original kept', async ({ page, studioOrigin }) => {
  await mockModels(page);
  await page.goto(studioOrigin);
  const reference = page.getByRole('region', { name: 'Reference image' });
  const removeBackground = reference.getByRole('button', { name: 'Remove background' });
  await expect(removeBackground).toHaveCount(0);
  const attach = async (action, name, buffer) => {
    const [chooser] = await Promise.all([
      page.waitForEvent('filechooser'), reference.getByRole('button', { name: action }).click(),
    ]);
    await chooser.setFiles({ name, mimeType: 'image/png', buffer });
    await expect(reference.getByRole('img', { name: `Reference preview: ${name}` })).toBeVisible();
  };
  await attach('Choose reference', 'ball.png', await readFile(new URL('../../../crates/core/tests/fixtures/red_ball.png', import.meta.url)));

  const cutOut = page.waitForResponse(response => response.request().method() === 'GET' && /\/assets\/asset_\w+$/.test(response.url()));
  await removeBackground.click();
  await expect(reference.getByRole('button', { name: 'Removing background…' })).toBeDisabled();
  await expect(reference.getByRole('img', { name: 'Reference preview: ball-cutout.png' })).toBeVisible({ timeout: 30_000 });
  expect((await (await cutOut).json()).metadata.operation).toBe('image.matte');
  await expect(removeBackground).toHaveCount(0);
  await page.getByRole('complementary', { name: 'Inventory' }).getByRole('tab', { name: 'Images' }).click();
  await expect(page.getByRole('button', { name: /^ball\.png/ })).toBeVisible();
  await expect(page.getByRole('button', { name: /^ball-cutout\.png/ })).toBeVisible();

  // An image with nothing in front of its background stays the reference.
  const notifications = page.getByRole('region', { name: /Notifications/ });
  await attach('Replace reference', 'plain.png', solid(120, 64));
  await removeBackground.click();
  await expect(notifications.getByText(/No subject was found/)).toBeVisible({ timeout: 30_000 });
  await expect(reference.getByRole('img', { name: 'Reference preview: plain.png' })).toBeVisible();
});
