import assert from 'node:assert/strict';
import test from 'node:test';
import { ApiResponseError, MeshHarborApi } from './api.ts';
import { REPEAT_SUBMISSION_MS, SubmissionKeys } from './submission-keys.ts';

test('an unanswered submission keeps its key, and an accepted one keeps it only briefly', () => {
  let now = 0;
  const keys = new SubmissionKeys(() => now);
  const first = keys.keyFor('cup');
  assert.match(first, /^[\x21-\x7e]{1,128}$/);
  now += 60_000;
  assert.equal(keys.keyFor('cup'), first, 'the response was lost');
  assert.notEqual(keys.keyFor('bowl'), first, 'a different body is a different submission');
  keys.accepted('cup');
  now += REPEAT_SUBMISSION_MS - 1;
  assert.equal(keys.keyFor('cup'), first, 'a double-click');
  now += 1;
  const again = keys.keyFor('cup');
  assert.notEqual(again, first, 'a deliberate repeat');
  keys.refused('cup');
  assert.notEqual(keys.keyFor('cup'), again, 'the engine refused it');
});

test('generation sends one key per submission and leaves other requests without one', async t => {
  const originalFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = originalFetch; });
  const sent = [];
  let answer = () => Promise.reject(new TypeError('Failed to fetch'));
  globalThis.fetch = (path, init = {}) => {
    sent.push({ path, key: new Headers(init.headers).get('Idempotency-Key'), body: init.body });
    return answer();
  };
  const api = new MeshHarborApi();
  const generate = prompt => api.createModelGenerationJobs({ kind: 'text', prompt }, 'tripo-h35', {});

  await assert.rejects(generate('A cup'), TypeError);
  answer = () => Promise.resolve(Response.json({ id: 'job' }, { status: 202 }));
  await generate('A cup');
  await generate('A cup');
  assert.equal(new Set(sent.map(({ key }) => key)).size, 1, 'the lost attempt, its retry and a double-click');
  await generate('A bowl');
  assert.notEqual(sent.at(-1).key, sent[0].key);

  answer = () => Promise.resolve(Response.json({ error: 'The queue is full.' }, { status: 409 }));
  await assert.rejects(generate('A plate'), ApiResponseError);
  await assert.rejects(generate('A plate'), /The queue is full/);
  assert.notEqual(sent.at(-1).key, sent.at(-2).key);

  answer = () => Promise.resolve(Response.json([]));
  await api.jobs();
  assert.equal(sent.at(-1).key, null);
});
