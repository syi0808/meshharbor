import assert from 'node:assert/strict';
import test from 'node:test';
import { applyPreviewMaterial, applyPreviewPartIsolation, applyPreviewPartMaterials, isLocalPreviewResource, restorePreviewMaterials, separatedPartNames } from './preview-display.ts';

test('triangle wireframe swaps preview materials and restores original references without changing geometry', () => {
  const sharedMaterial = { name: 'shared material', wireframe: false };
  const materialOne = { name: 'first material', wireframe: false };
  const materialTwo = { name: 'second material', wireframe: false };
  const multiMaterials = [materialOne, materialTwo];
  const geometryOne = { positions: [0, 1, 2], indices: [0, 1, 2] };
  const geometryTwo = { positions: [3, 4, 5], indices: [0, 1, 2] };
  const geometryThree = { positions: [6, 7, 8], indices: [0, 1, 2] };
  const firstMesh = { geometry: geometryOne, material: sharedMaterial };
  const groupedMesh = { geometry: geometryTwo, material: multiMaterials };
  const secondSharedMesh = { geometry: geometryThree, material: sharedMaterial };
  const meshes = [firstMesh, groupedMesh, secondSharedMesh];
  const wireframeMaterial = { name: 'temporary triangle wireframe', wireframe: true };
  const originals = new Map();

  applyPreviewMaterial(meshes, wireframeMaterial, originals);

  assert.strictEqual(firstMesh.material, wireframeMaterial);
  assert.deepEqual(groupedMesh.material, [wireframeMaterial, wireframeMaterial]);
  assert.equal(groupedMesh.material.length, multiMaterials.length);
  assert.strictEqual(secondSharedMesh.material, wireframeMaterial);
  assert.strictEqual(originals.get(firstMesh), sharedMaterial);
  assert.strictEqual(originals.get(groupedMesh), multiMaterials);
  assert.strictEqual(originals.get(secondSharedMesh), sharedMaterial);
  assert.equal(sharedMaterial.wireframe, false);
  assert.equal(materialOne.wireframe, false);
  assert.equal(materialTwo.wireframe, false);
  assert.strictEqual(firstMesh.geometry, geometryOne);
  assert.strictEqual(groupedMesh.geometry, geometryTwo);
  assert.strictEqual(secondSharedMesh.geometry, geometryThree);

  const appliedGroupedMaterials = groupedMesh.material;
  applyPreviewMaterial(meshes, wireframeMaterial, originals);
  assert.strictEqual(groupedMesh.material, appliedGroupedMaterials, 'repeated toggles must not replace the captured original');

  restorePreviewMaterials(originals);
  assert.strictEqual(firstMesh.material, sharedMaterial);
  assert.strictEqual(groupedMesh.material, multiMaterials);
  assert.strictEqual(secondSharedMesh.material, sharedMaterial);
  assert.equal(originals.size, 0);

  applyPreviewMaterial(meshes, wireframeMaterial, originals);
  restorePreviewMaterials(originals);
  assert.strictEqual(groupedMesh.material, multiMaterials, 'a later toggle cycle still restores the same original array');
});


test('preview can resolve embedded image bytes without allowing remote resources', () => {
  const origin = 'http://127.0.0.1:7432';
  assert.equal(isLocalPreviewResource('data:image/png;base64,AA==', origin), true);
  assert.equal(isLocalPreviewResource(`blob:${origin}/72bad282-a191-447f-9e56-05d26a461671`, origin), true);
  for (const url of ['/image.png', `${origin}/image.png`, 'https://example.com/image.png',
    'blob:https://example.com/id', `blob:${origin}0/wrong-port`]) {
    assert.equal(isLocalPreviewResource(url, origin), false);
  }
});

test('part highlighting colors each primitive and dims unselected parts without losing original materials', () => {
  const original = { name: 'original' };
  const firstPart = { material: original };
  const secondPart = { material: original };
  const duplicate = { material: original };
  const parts = new Map([[firstPart, 0], [secondPart, 1], [duplicate, 0]]);
  const materials = [{ name: 'orange' }, { name: 'blue' }];
  const dimmed = { name: 'dimmed' };
  const originals = new Map();
  applyPreviewPartMaterials(parts, materials, dimmed, null, originals);
  assert.equal(firstPart.material, materials[0]);
  assert.equal(secondPart.material, materials[1]);
  assert.equal(duplicate.material, materials[0]);
  restorePreviewMaterials(originals);
  applyPreviewPartMaterials(parts, materials, dimmed, 1, originals);
  assert.equal(firstPart.material, dimmed);
  assert.equal(secondPart.material, materials[1]);
  assert.equal(duplicate.material, dimmed);
  restorePreviewMaterials(originals);
  assert.equal(secondPart.material, original);
  assert.equal(firstPart.material, original);
});

test('only a part separation result with a bounded primitive count can enable part display', () => {
  const names = separatedPartNames({
    operation: 'mesh.separate_parts', report: { output_primitives: 256, grouped_components: 10 },
  });
  assert.deepEqual([names.length, names[0], names[254], names[255]], [256, 'Part 1', 'Part 255', 'Grouped fragments']);
  assert.deepEqual(separatedPartNames({ operation: 'mesh.separate_parts', report: { output_primitives: 2, grouped_components: 0 } }),
    ['Part 1', 'Part 2']);
  assert.deepEqual(separatedPartNames({ operation: 'mesh.repart' }), ['Remaining model', 'Separated part']);
  assert.equal(separatedPartNames({ operation: 'mesh.cleanup', report: { output_primitives: 2 } }), null);
  assert.equal(separatedPartNames({ operation: 'mesh.separate_parts', report: { output_primitives: 257 } }), null);
});

test('part isolation follows the selection and restores only visibility it changed', () => {
  const firstPart = { visible: true };
  const secondPart = { visible: true };
  const anotherInstance = { visible: true };
  const alreadyHidden = { visible: false };
  const meshParts = new Map([[firstPart, 0], [secondPart, 1], [anotherInstance, 0], [alreadyHidden, 1]]);
  const originalVisibility = new Map();

  applyPreviewPartIsolation(meshParts, 0, originalVisibility);
  assert.deepEqual([...meshParts.keys()].map(mesh => mesh.visible), [true, false, true, false]);
  applyPreviewPartIsolation(meshParts, 1, originalVisibility);
  assert.deepEqual([...meshParts.keys()].map(mesh => mesh.visible), [false, true, false, false]);
  applyPreviewPartIsolation(meshParts, null, originalVisibility);
  assert.deepEqual([...meshParts.keys()].map(mesh => mesh.visible), [true, true, true, false]);
  assert.equal(originalVisibility.size, 0);
});

test('a preview request survives one consumer abort and briefly covers a delayed thumbnail', async () => {
  const { createPreviewLoader } = await import('./preview-requests.ts');
  const asset = { id: 'panel' };
  const signals = [];
  let complete;
  const load = createPreviewLoader((_, signal) => {
    signals.push(signal);
    return new Promise(resolve => { complete = resolve; });
  }, () => asset.id);
  const first = new AbortController();
  const thumb = load(asset, first.signal);
  const viewport = load(asset, new AbortController().signal);
  first.abort();
  await assert.rejects(thumb, { name: 'AbortError' });
  assert.equal(signals[0].aborted, false);
  const blob = new Blob(['model']);
  complete(blob);
  assert.equal(await viewport, blob);
  assert.equal(await load(asset), blob);
  assert.equal(signals.length, 1);
});

test('abandoned or failed transfers are not cached and cannot evict a replacement', async () => {
  const { createPreviewLoader } = await import('./preview-requests.ts');
  const asset = { id: 'panel' };
  const transfers = [];
  const load = createPreviewLoader((_, signal) => new Promise((resolve, reject) => {
    transfers.push({ signal, resolve, reject });
  }), () => null);
  const controller = new AbortController();
  const pending = load(asset, controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(transfers[0].signal.aborted, true);
  const retry = load(asset);
  transfers[0].resolve(new Blob());
  transfers[1].reject(new Error('offline'));
  await assert.rejects(retry, /offline/);
  const last = load(asset);
  transfers[2].resolve(new Blob(['retry']));
  assert.equal((await last).size, 5);
});
