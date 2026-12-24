import assert from 'node:assert/strict';
import test from 'node:test';
import { MeshHarborApi } from './api.ts';
import { API_TOKEN_KEY, forgetApiToken, headerToken, loadApiToken, saveApiToken } from './api-token.ts';

function useStorage(t, storage) {
  globalThis.window = { localStorage: storage };
  t.after(() => { forgetApiToken(); delete globalThis.window; });
}

function memoryStorage() {
  const items = new Map();
  return {
    getItem: key => items.get(key) ?? null,
    setItem: (key, value) => { items.set(key, value); },
    removeItem: key => { items.delete(key); },
  };
}

test('a refused token is dropped without losing a newer one from another tab', t => {
  useStorage(t, memoryStorage());
  saveApiToken('first');
  window.localStorage.setItem(API_TOKEN_KEY, 'second');
  forgetApiToken('first');
  assert.equal(loadApiToken(), 'second');
  forgetApiToken('second');
  assert.equal(loadApiToken(), null);
});

test('without storage a token still works for this page', t => {
  const blocked = () => { throw new Error('Storage is disabled.'); };
  useStorage(t, { getItem: blocked, setItem: blocked, removeItem: blocked });
  assert.equal(loadApiToken(), null);
  saveApiToken('only-here');
  assert.equal(loadApiToken(), 'only-here');
  forgetApiToken();
  assert.equal(loadApiToken(), null);
});

test('only text that fits in a header is sent as a token', () => {
  assert.equal(headerToken('  secret-token\n'), 'secret-token');
  for (const input of ['', '   ', 'two\nlines', '토큰', 'tab\there']) assert.equal(headerToken(input), null);
});

test('the token is sent on every request, only when the engine asks for one, and dropped on 401', async t => {
  useStorage(t, memoryStorage());
  const originalFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = originalFetch; });
  const engine = { required: false, token: 'right-token' };
  const calls = [];
  globalThis.fetch = async (path, init = {}) => {
    const authorization = new Headers(init.headers).get('Authorization');
    calls.push({ path: String(path), authorization });
    if (path === '/api/v1/health') return Response.json({ status: 'ok', service: 'meshharbor', ...(engine.required ? { auth_required: true } : {}) });
    if (engine.required && authorization !== `Bearer ${engine.token}`) return Response.json({ error: 'Token required.' }, { status: 401 });
    return path.includes('/artifacts/') ? new Response('glb') : Response.json([]);
  };
  const api = new MeshHarborApi();
  const refused = [];
  api.onUnauthorized = hadToken => refused.push(hadToken);

  // A token left over from another session means nothing to an open engine.
  saveApiToken('left-over');
  await api.health();
  await api.jobs();
  await api.downloadArtifactById('artifact_1');
  assert.ok(calls.every(({ authorization }) => authorization === null));

  engine.required = true;
  await api.health();
  await assert.rejects(api.downloadArtifactById('artifact_1'), /401/);
  assert.equal(loadApiToken(), null);
  await assert.rejects(api.jobs(), /Token required/);
  assert.deepEqual(refused, [true, false]);

  assert.equal(await api.signIn('wrong-token'), false);
  assert.equal(loadApiToken(), null);
  assert.equal(await api.signIn('right-token'), true);
  assert.equal(loadApiToken(), 'right-token');
  calls.length = 0;
  await api.jobs();
  await api.downloadArtifactById('artifact_1');
  await api.downloadBlenderAddon();
  assert.ok(calls.every(({ authorization }) => authorization === 'Bearer right-token'));
  assert.ok(calls.every(({ path }) => !path.includes('right-token')));
  await api.health();
  assert.equal(calls.at(-1).authorization, null);
});
