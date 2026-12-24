import assert from 'node:assert/strict';
import test from 'node:test';
import { moveCrosshair, pixelAt, repartParameters, selectionStatus } from './repart.ts';

const views = { size: 1024 };

test('a click names the pixel under it at any display size', () => {
  const picture = { left: 100, top: 50, width: 256, height: 256 };
  assert.deepEqual(pixelAt({ clientX: 100, clientY: 50 }, picture, views), [0, 0]);
  assert.deepEqual(pixelAt({ clientX: 228, clientY: 114 }, picture, views), [512, 256]);
  assert.deepEqual(pixelAt({ clientX: 356, clientY: 400 }, picture, views), [1023, 1023]);
  assert.deepEqual(pixelAt({ clientX: 99, clientY: 49 }, picture, views), [0, 0]);
});

test('arrow keys move the crosshair within the view and leave other keys alone', () => {
  assert.deepEqual(moveCrosshair([512, 512], 'ArrowRight', false, views), [544, 512]);
  assert.deepEqual(moveCrosshair([512, 512], 'ArrowUp', true, views), [512, 508]);
  assert.deepEqual(moveCrosshair([1020, 3], 'ArrowRight', false, views), [1023, 3]);
  assert.deepEqual(moveCrosshair([1020, 3], 'ArrowUp', false, views), [1020, 0]);
  assert.equal(moveCrosshair([512, 512], 'Enter', false, views), null);
});

test('a selection is sent as included and excluded points of one view', () => {
  assert.deepEqual(repartParameters({
    view: 4,
    clicks: [{ at: [10, 20], include: true }, { at: [30, 40], include: false }, { at: [50, 60], include: true }],
  }), { view: 4, include: [[10, 20], [50, 60]], exclude: [[30, 40]] });
});

test('the status counts the points and says what the preview is doing', () => {
  const selection = { view: 0, clicks: [{ at: [10, 20], include: true }] };
  const idle = { updating: false, problem: null };
  assert.equal(selectionStatus({ view: 0, clicks: [] }, idle), 'No points yet');
  assert.equal(selectionStatus(selection, idle), '1 of 16 points');
  assert.equal(selectionStatus(selection, { updating: true, problem: null }), '1 of 16 points. Updating the preview…');
  assert.equal(selectionStatus(selection, { updating: false, problem: 'No part was found there.' }),
    '1 of 16 points. No preview: No part was found there.');
});
