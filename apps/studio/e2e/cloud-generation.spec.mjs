import { expect } from '@playwright/test';
import { test } from './studio-fixture.mjs';

test('connected cloud models are selectable without a local model environment', async ({ page, studioOrigin }) => {
  const models = [
    { provider: 'tripo', backend_id: 'tripo-h31', title: 'Tripo H3.1', prompt_max_chars: 1024, connected: false },
    { provider: 'meshy', backend_id: 'meshy-75', title: 'Meshy 7.5', prompt_max_chars: 800, connected: false },
  ];
  await page.route('**/api/v1/runtime', route => route.fulfill({ json: {
    platform: 'windows',
    environment: { ready: false, python_versions: [] },
    model_catalog: [],
    model_backends: [],
    cloud_models: models,
  } }));
  for (const model of models) {
    await page.route(`**/api/v1/connections/cloud/${model.provider}`, route => {
      model.connected = route.request().method() === 'POST';
      if (model.connected) expect(route.request().postDataJSON()).toEqual({ api_key: `test-${model.provider}` });
      return route.fulfill({ json: model });
    });
  }
  await page.route('**/api/v1/generation', route => {
    expect(route.request().postDataJSON()).toEqual({
      input: { kind: 'text', prompt: 'A ceramic cup' },
      parameters: { backend_id: 'meshy-75' },
    });
    return route.fulfill({ status: 202, json: {
      id: 'test-cloud-job', operation: 'model.generate', state: 'queued', progress: 0,
      parameters: { backend_id: 'meshy-75', provider: 'meshy', input_mode: 'text' },
      created_at: '1796600000000', updated_at: '1796600000000',
    } });
  });

  await page.goto(studioOrigin);
  await page.getByRole('button', { name: 'Connect cloud provider' }).click();
  await expect(page).toHaveURL(/\/settings\/connections$/);
  for (const [model, provider] of [[models[0], 'Tripo'], [models[1], 'Meshy']]) {
    const card = page.getByRole('article', { name: model.title });
    await card.getByLabel(`${provider} API key`).fill(`test-${model.provider}`);
    await card.getByRole('button', { name: 'Connect', exact: true }).click();
    await expect(card.getByText('Connected', { exact: true })).toBeVisible();
  }
  await page.getByRole('button', { name: 'Workbench' }).click();
  const picker = page.getByLabel('Generation model');
  await expect(picker).toHaveValue('');
  await expect(picker.getByRole('option', { name: 'Tripo H3.1 (cloud)' })).toHaveCount(1);
  await picker.selectOption('meshy-75');
  await page.getByLabel('Input type').selectOption('text');
  await expect(page.getByText('Sends your prompt to Meshy', { exact: false })).toBeVisible();
  const prompt = page.getByLabel('Text prompt');
  await prompt.fill('x'.repeat(801));
  await expect(page.getByRole('alert').filter({ hasText: '800 characters' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Generate 3D' })).toBeDisabled();
  await prompt.fill('A ceramic cup');
  const submitted = page.waitForResponse('**/api/v1/generation');
  await page.getByRole('button', { name: 'Generate 3D' }).click();
  expect((await submitted).status()).toBe(202);

  await page.goto(`${studioOrigin}/settings/connections`);
  const meshy = page.getByRole('article', { name: 'Meshy 7.5' });
  await meshy.getByRole('button', { name: 'Disconnect' }).click();
  await expect(meshy.getByLabel('Meshy API key')).toBeVisible();
  await page.goto(studioOrigin);
  await expect(picker.getByRole('option', { name: 'Tripo H3.1 (cloud)' })).toHaveCount(1);
  await expect(picker.getByRole('option', { name: 'Meshy 7.5 (cloud)' })).toHaveCount(0);
});
