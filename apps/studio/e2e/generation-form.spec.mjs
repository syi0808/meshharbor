import { expect } from '@playwright/test';
import { PNG } from 'pngjs';
import { test } from './studio-fixture.mjs';

const png = shade => {
  const image = new PNG({ width: 2, height: 2 });
  image.data.fill(shade);
  return PNG.sync.write(image);
};

async function mockModels(page) {
  const profile = (id, generation) => ({ id, ready: true, installable: true, multiview_ready: true, generation: { id, ...generation } });
  await page.route('**/api/v1/runtime', route => route.fulfill({ json: {
    platform: 'macos', status: 'ready_for_mesh_operations',
    model_catalog: ['words', 'views'].map(id => ({ id, title: id, backend_ids: [id] })),
    model_backends: [
      profile('words', { input_modes: ['image', 'text'], parameters: [{ id: 'seed', kind: 'integer', label: 'Seed', min: 0, default: 42 }] }),
      profile('views', { view_modes: ['single', 'four', 'custom'], max_views: 8, parameters: [] }),
    ],
  } }));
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
