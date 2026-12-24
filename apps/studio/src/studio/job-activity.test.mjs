import assert from 'node:assert/strict';
import test from 'node:test';
import { remainingTime, stagePercent } from './job-activity.ts';

const running = extra => ({ id: 'job', operation: 'model.generate', state: 'running', ...extra });

test('a stage that counts its steps has a percentage', () => {
  assert.equal(stagePercent(running({ stage_progress: { done: 3, total: 12 } })), 25);
  assert.equal(stagePercent(running({ stage_progress: null })), null);
  assert.equal(stagePercent(running({ stage_progress: { done: 0, total: 0 } })), null);
  assert.equal(stagePercent({ ...running({ stage_progress: { done: 3, total: 12 } }), state: 'succeeded' }), null);
});

test('the remaining time is rounded, and shown only while a job runs', () => {
  assert.equal(remainingTime(running({ expected_end: 400_000 }), 100_000), 'About 5 min left');
  assert.equal(remainingTime(running({ expected_end: 130_000 }), 100_000), 'Less than a minute left');
  assert.equal(remainingTime(running({ expected_end: 90_000 }), 100_000), 'Almost done');
  assert.equal(remainingTime(running({}), 100_000), null);
  assert.equal(remainingTime({ ...running({ expected_end: 400_000 }), state: 'cancelling' }, 100_000), null);
});
