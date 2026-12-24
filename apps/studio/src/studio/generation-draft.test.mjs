import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeGenerationDraft, EMPTY_GENERATION_DRAFT } from './generation-draft.ts';

const camera = { azimuth_degrees: '90', elevation_degrees: '', distance: '3.5', fov_degrees: '20' };

test('a generation draft survives storage with asset IDs only', () => {
  const draft = {
    modelId: 'pixal3d', inputMode: 'image', viewMode: 'custom', prompt: '컵 "one"\nline',
    parameters: { 'pixal3d-mlx': { seed: '17', texture_size: '' } }, reference: 'asset_front',
    views: { custom: [{ image: 'asset_front', camera }, { image: null, camera }] },
  };
  assert.deepEqual(decodeGenerationDraft(JSON.stringify(draft)), draft);
});

test('missing, damaged or foreign draft data never breaks the form', () => {
  for (const stored of [null, '', '{', 'null', '3', '[]', '{}']) {
    assert.deepEqual(decodeGenerationDraft(stored), EMPTY_GENERATION_DRAFT);
  }
  assert.deepEqual(decodeGenerationDraft(JSON.stringify({
    modelId: 7, inputMode: 'voice', viewMode: 'nine', prompt: null, reference: { id: 'asset_x' },
    parameters: { model: { seed: 3, steps: '12' }, broken: 'x' },
    views: { four: 'x', six: [], custom: [null, { image: 4, camera: { distance: '2' } }], other: [{}] },
  })), {
    ...EMPTY_GENERATION_DRAFT,
    parameters: { model: { steps: '12' }, broken: {} },
    views: { custom: [
      { image: null, camera: { azimuth_degrees: '', elevation_degrees: '', distance: '', fov_degrees: '' } },
      { image: null, camera: { azimuth_degrees: '', elevation_degrees: '', distance: '2', fov_degrees: '' } },
    ] },
  });
});
