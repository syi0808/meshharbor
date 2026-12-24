import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import test from 'node:test';
import vm from 'node:vm';
import { withoutDynamicCode } from './basis-transcoder.ts';

// Textures written by the engine: 8 x 8 texels, one color above another.
const color = Buffer.from('q0tUWCAyMLsNChoKAAAAAAEAAAAIAAAACAAAAAAAAAAAAAAAAQAAAAQAAAABAAAAsAAAACwAAADcAAAAHAAAAPgAAAAAAAAA2gAAAAAAAADVAQAAAAAAAAMAAAAAAAAAAAAAAAAAAADUAQAAAAAAAA' +
  'EAAAAAAAAAAAAAAAAAAADTAQAAAAAAAAEAAAAAAAAAAAAAAAAAAADSAQAAAAAAAAEAAAAAAAAAAAAAAAAAAAAsAAAAAAAAAAIAKACjAQIAAwMAAAAAAAAAAAAAAAA/AAAAAAAAAAAA/////xUAAABL' +
  'VFh3cml0ZXIATWVzaEhhcmJvcgAAAAAFAAQANgAAABEAAAAvAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAQ' +
  'AAAAAAAAAAAAAAIEAMgAEAAEDYDlkYdw8gCoAAAAAgCNq9WoIWwJQAAAAAAAASLYAARAAIAAAAgCSjH0b9iUYArKpSVa1SVVUFAAAA+P///wcAwUQAAAAAAAAS5b9NARABAAAAAAgySoCoDQMAAICw' +
  'cCSSERoATAAAAAAAACCAAAsVKWb+AQ==', 'base64');
const normal = Buffer.from('q0tUWCAyMLsNChoKAAAAAAEAAAAIAAAACAAAAAAAAAAAAAAAAQAAAAQAAAAAAAAAsAAAACwAAADcAAAAHAAAAAAAAAAAAAAAAAAAAAAAAAAwAQAAAAAAAEAAAAAAAAAAQAAAAAAAAAAgAQAAAAAAAB' +
  'AAAAAAAAAAEAAAAAAAAAAQAQAAAAAAABAAAAAAAAAAEAAAAAAAAAAAAQAAAAAAABAAAAAAAAAAEAAAAAAAAAAsAAAAAAAAAAIAKACmAQEAAwMAABAAAAAAAAAAAAB/AAAAAAAAAAAA/////xUAAABL' +
  'VFh3cml0ZXIATWVzaEhhcmJvcgAAAAAAAAAAAAAAAPff0ug//BIBAAAAAAAAAAD1a+f//60XZQzw//8PAAAA9SXn//+rmeMNAPD/DwAAAPdfC+M/9koAAAAAAAAAAAD3XwvjP/ZKAAAAAAAAAAAA91' +
  '967j/82QEAAAAAAAAAAPdfeu4//NkBAAAAAAAAAAA=', 'base64');
const RGBA32 = 13;

const libraries = createRequire(import.meta.url);
const transcoder = kind => libraries.resolve(`three/examples/jsm/libs/basis/basis_transcoder.${kind}`);

/** The bundled transcoder in a realm that forbids eval, like the page. */
async function load(source) {
  const realm = vm.createContext({ console }, { codeGeneration: { strings: false, wasm: true } });
  // A worker, as far as the script can tell.
  vm.runInContext('globalThis.self = globalThis; globalThis.WorkerGlobalScope = class {}; globalThis.location = { href: "" };', realm);
  vm.runInContext(source, realm);
  const basis = await realm.BASIS({ wasmBinary: readFileSync(transcoder('wasm')) });
  basis.initializeBasis();
  return basis;
}

function close(actual, expected) {
  return actual.length === expected.length && actual.every((value, index) => Math.abs(value - expected[index]) <= 4);
}

test('the transcoder decodes engine textures without evaluating strings', async () => {
  const source = readFileSync(transcoder('js'), 'utf8');
  await assert.rejects(load(source), /Code generation from strings/);

  const basis = await load(withoutDynamicCode(source));
  for (const [bytes, uastc, top, bottom] of [
    [color, false, [225, 25, 16, 255], [16, 190, 25, 255]],
    [normal, true, [255, 90, 24, 255], [255, 210, 115, 255]],
  ]) {
    const file = new basis.KTX2File(new Uint8Array(bytes));
    assert.ok(file.isValid());
    assert.equal(Boolean(file.isUASTC()), uastc);
    assert.deepEqual([file.getWidth(), file.getHeight(), file.getLevels()], [8, 8, 4]);
    assert.ok(file.startTranscoding());
    for (let level = 0; level < 4; level += 1) {
      const rgba = new Uint8Array(file.getImageTranscodedSizeInBytes(level, 0, 0, RGBA32));
      assert.ok(file.transcodeImage(rgba, level, 0, 0, RGBA32, 0, -1, -1));
      if (level > 0) continue;
      assert.ok(close([...rgba.slice(0, 4)], top), `${rgba.slice(0, 4)}`);
      assert.ok(close([...rgba.slice(-4)], bottom), `${rgba.slice(-4)}`);
    }
    file.close();
    file.delete();
  }
});

test('an unknown transcoder is refused instead of failing in the browser', () => {
  assert.throws(() => withoutDynamicCode('var BASIS;'), /not supported/);
});
