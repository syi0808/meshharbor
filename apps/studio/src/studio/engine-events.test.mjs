import assert from 'node:assert/strict';
import test from 'node:test';
import { setTimeout as pause } from 'node:timers/promises';
import { EngineEvents, pollEngine } from './engine-events.ts';

const encoder = new TextEncoder();
const changed = 'event: jobs\ndata: {}\n\n';

function engine() {
  const connections = [];
  return {
    connections,
    open: async signal => new ReadableStream({
      start(controller) {
        connections.push({ signal, send: text => controller.enqueue(encoder.encode(text)), close: () => controller.close() });
      },
    }),
  };
}

test('events reach listeners whole, even if they arrive in pieces, and comments do not', async () => {
  const events = new EngineEvents();
  const { connections, open } = engine();
  let heard = 0;
  events.subscribe(() => { heard += 1; });
  const disconnect = events.connect(open);
  await pause(5);
  connections[0].send(':\n\n');
  await pause(5);
  assert.deepEqual([heard, events.live], [0, false]);
  connections[0].send(changed.slice(0, 9));
  await pause(5);
  assert.equal(heard, 0);
  connections[0].send(changed.slice(9));
  await pause(5);
  assert.deepEqual([heard, events.live], [1, true]);
  // A lost connection is worth a look at once, because the engine may be gone.
  connections[0].close();
  await pause(5);
  assert.deepEqual([heard, events.live], [2, false]);
  disconnect();
});

test('disconnecting ends the request and stays quiet', async () => {
  const events = new EngineEvents();
  const { connections, open } = engine();
  let heard = 0;
  const disconnect = events.connect(open);
  await pause(5);
  events.subscribe(() => { heard += 1; });
  disconnect();
  assert.ok(connections[0].signal.aborted);
  await pause(5);
  assert.equal(heard, 0);
});

test('polling follows events, catches changes during a read, and falls back to its interval', async () => {
  const events = new EngineEvents();
  const { connections, open } = engine();
  let reads = 0;
  let finishRead;
  const polling = pollEngine(events, 20, () => {
    reads += 1;
    return new Promise(resolve => { finishRead = resolve; });
  });
  assert.equal(reads, 1);
  finishRead();
  await pause(60);
  assert.equal(reads, 2, 'no events: the interval applies');

  const disconnect = events.connect(open);
  await pause(5);
  connections[0].send(changed);
  await pause(5);
  assert.equal(reads, 2, 'the change arrived during a read');
  finishRead();
  await pause(5);
  assert.equal(reads, 3, 'so it is read again afterwards');
  finishRead();
  await pause(60);
  assert.equal(reads, 3, 'live events replace the interval');
  connections[0].send(changed);
  await pause(5);
  assert.equal(reads, 4);
  finishRead(false);
  await pause(5);
  connections[0].send(changed);
  await pause(5);
  assert.equal(reads, 4, 'a finished poll ignores events');
  polling.stop();
  disconnect();
});
