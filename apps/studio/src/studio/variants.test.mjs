import assert from 'node:assert/strict';
import test from 'node:test';
import { otherVariants, variantJobs } from './variants.ts';

const job = (id, seed, state = 'succeeded', extra = {}) => ({
  id, operation: 'model.generate', state, created_at: String(seed), updated_at: String(seed),
  parameters: { batch_id: 'batch', seed },
  result: state === 'succeeded' ? { asset_id: `asset_${id}` } : null,
  ...extra,
});
const asset = (id, trashed = false) => ({ id: `asset_${id}`, trashed });
const ids = jobs => jobs.map(({ id }) => id);

test('variants are the jobs of the shown model, by seed', () => {
  const jobs = [job('c', 242, 'running'), job('b', 142), job('other', 1, 'succeeded', { parameters: { seed: 1 } }), job('a', 42)];
  const assets = [asset('a'), asset('b'), asset('other')];
  assert.deepEqual(ids(variantJobs(jobs, { assetId: 'asset_b' }, assets)), ['a', 'b', 'c']);
  assert.deepEqual(ids(variantJobs(jobs, { job: jobs[0], assetId: null }, assets)), ['a', 'b', 'c']);
  assert.deepEqual(variantJobs(jobs, { assetId: 'asset_other' }, assets), []);
  assert.deepEqual(variantJobs(jobs, { assetId: null }, assets), []);
});

test('a retry replaces the job with its seed, and a stopped job is left out', () => {
  const failed = job('failed', 142, 'failed');
  const retried = job('retried', 142, 'running', { created_at: '900' });
  const jobs = [retried, failed, job('stopped', 242, 'cancelled'), job('a', 42)];
  assert.deepEqual(ids(variantJobs(jobs, { assetId: 'asset_a' }, [asset('a')])), ['a', 'retried']);
});

test('nothing is left to choose once the others are in Trash', () => {
  const jobs = [job('a', 42), job('b', 142)];
  assert.deepEqual(variantJobs(jobs, { assetId: 'asset_a' }, [asset('a'), asset('b', true)]), []);
});

test('keeping one variant names the jobs to stop and the models to remove', () => {
  const variants = [job('a', 42), job('b', 142), job('c', 242, 'running'), job('d', 342, 'failed')];
  const { unfinished, assetIds } = otherVariants(variants, 'asset_a');
  assert.deepEqual(ids(unfinished), ['c']);
  assert.deepEqual(assetIds, ['asset_b']);
});
