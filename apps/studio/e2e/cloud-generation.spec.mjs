import { expect } from '@playwright/test';
import { test } from './studio-fixture.mjs';

test('connected cloud models are selectable without a local model environment', async ({ page, studioOrigin }) => {
  const connectedProviders = new Set();
  let models = [];
  await page.route('**/api/v1/runtime', async route => {
    const response = await route.fetch({ headers: { ...route.request().headers(), origin: studioOrigin } });
    expect(response.ok()).toBe(true);
    const runtime = await response.json();
    models = runtime.cloud_models.map(model => ({ ...model, connected: connectedProviders.has(model.provider) }));
    return route.fulfill({ response, json: {
      ...runtime,
      environment: { ready: false, python_versions: [] },
      model_catalog: [],
      model_backends: [],
      cloud_models: models,
    } });
  });
  for (const provider of ['tripo', 'meshy']) {
    await page.route(`**/api/v1/connections/cloud/${provider}`, route => {
      const connected = route.request().method() === 'POST';
      if (connected) expect(route.request().postDataJSON()).toEqual({ api_key: `test-${provider}` });
      if (connected) connectedProviders.add(provider);
      else connectedProviders.delete(provider);
      const providerModels = models.filter(model => model.provider === provider);
      for (const model of providerModels) model.connected = connected;
      return route.fulfill({ json: providerModels[0] });
    });
  }
  await page.route('**/api/v1/generation', route => {
    expect(route.request().postDataJSON()).toEqual({
      input: { kind: 'text', prompt: 'A ceramic cup' },
      parameters: { backend_id: 'meshy-t25', tuning: { target_polycount: 12000, texture_model: 'meshy-n1' } },
    });
    return route.fulfill({ status: 202, json: {
      id: 'test-cloud-job', operation: 'model.generate', state: 'queued', progress: 0,
      parameters: { backend_id: 'meshy-t25', provider: 'meshy', input_mode: 'text' },
      created_at: '1796600000000', updated_at: '1796600000000',
    } });
  });

  await page.goto(studioOrigin);
  await page.getByRole('button', { name: 'Connect cloud provider' }).click();
  await expect(page).toHaveURL(/\/settings\/connections$/);
  for (const provider of ['Tripo', 'Meshy']) {
    const card = page.getByRole('article', { name: provider, exact: true });
    await card.getByLabel(`${provider} API key`).fill(`test-${provider.toLowerCase()}`);
    await card.getByRole('button', { name: 'Connect', exact: true }).click();
    await expect(card.getByText('Connected', { exact: true })).toBeVisible();
  }
  await page.getByRole('button', { name: 'Workbench' }).click();
  const picker = page.getByLabel('Generation model');
  await expect(picker).toHaveValue('');
  const modelCount = provider => models.filter(model => model.provider === provider).length;
  await expect(picker.locator('optgroup[label="Tripo (cloud)"] option')).toHaveCount(modelCount('tripo'));
  await expect(picker.locator('optgroup[label="Meshy (cloud)"] option')).toHaveCount(modelCount('meshy'));

  const options = page.getByRole('region', { name: 'Model settings' });
  await picker.selectOption('tripo-h35');
  await expect(options.getByLabel('Geometry quality', { exact: true })).toBeVisible();
  await options.getByRole('button', { name: 'Reference', exact: true }).click();
  await expect(options.getByLabel('Upscale reference image', { exact: true })).toBeVisible();
  await picker.selectOption('tripo-p2');
  await expect(options.getByLabel('Geometry quality', { exact: true })).toHaveCount(0);
  await expect(options.getByLabel('Face limit', { exact: true })).toHaveAttribute('max', '50000');
  if (models.some(model => model.backend_id === 'meshy-7')) {
    await picker.selectOption('meshy-7');
    await expect(page.getByText('Image input only.', { exact: false })).toBeVisible();
    await expect(page.getByLabel('Input type')).toHaveCount(0);
  }
  await picker.selectOption('meshy-t25');
  const autoPolycount = options.getByRole('checkbox', { name: 'Estimate target face count' });
  const targetPolycount = options.getByLabel('Target face count', { exact: true });
  await expect(targetPolycount).toHaveAttribute('max', '30000');
  await autoPolycount.check();
  await expect(targetPolycount).toHaveCount(0);
  await page.getByLabel('Input type').selectOption('text');
  await expect(autoPolycount).toHaveCount(0);
  await targetPolycount.fill('12000');
  await options.getByRole('button', { name: 'Texture', exact: true }).click();
  const texture = options.getByLabel('Texture model', { exact: true });
  const resolution = options.getByLabel('Texture resolution', { exact: true });
  await resolution.selectOption('8k');
  await texture.selectOption('meshy-n1');
  await expect(resolution).toHaveValue('2k');
  await expect(resolution).toBeDisabled();
  await expect(options.getByLabel('PBR maps', { exact: true })).toHaveCount(0);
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
  const meshy = page.getByRole('article', { name: 'Meshy', exact: true });
  await meshy.getByRole('button', { name: 'Disconnect' }).click();
  await expect(meshy.getByLabel('Meshy API key')).toBeVisible();
  await page.goto(studioOrigin);
  await expect(picker.locator('optgroup[label="Tripo (cloud)"] option')).toHaveCount(modelCount('tripo'));
  await expect(picker.locator('optgroup[label="Meshy (cloud)"]')).toHaveCount(0);
});
