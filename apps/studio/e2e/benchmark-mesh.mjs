// Opt-in regression run for local, static, indexed GLB models. No network fixtures.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from '@playwright/test';
import { PNG } from 'pngjs';
import { withEmbeddedStudio } from '../../../scripts/embedded-studio-test-server.mjs';

const binary = resolve(process.env.MESHHARBOR_BINARY ?? fileURLToPath(new URL(
  '../../../target/release/meshharbor' + (process.platform === 'win32' ? '.exe' : ''), import.meta.url,
)));
const { values: { operation }, positionals } = parseArgs({
  options: { operation: { type: 'string', default: 'render.optimize' } }, allowPositionals: true,
});
assert(['render.optimize', 'mesh.cleanup'].includes(operation), 'Expected render.optimize or mesh.cleanup');
const files = positionals.map(file => resolve(file));
assert(files.length, 'Usage: node e2e/benchmark-mesh.mjs [--operation mesh.cleanup] model.glb [more.glb ...]');
assert(existsSync(binary), 'Build the release CLI first, or set MESHHARBOR_BINARY.');

function run(directory, args, measure = false) {
  // RSS belongs to the isolated CLI process, not this runner or the renderer.
  const timeFlag = measure && existsSync('/usr/bin/time') && { darwin: '-l', linux: '-v' }[process.platform];
  const command = [binary, '--data-dir', directory, 'local', ...args];
  if (timeFlag) command.unshift('/usr/bin/time', timeFlag);
  const start = performance.now();
  const child = spawnSync(command[0], command.slice(1), {
    encoding: 'utf8', env: { ...process.env, LC_ALL: 'C' },
  });
  const elapsedMs = performance.now() - start;
  if (child.error) throw child.error;
  assert.equal(child.status, 0, child.stderr);
  const rss = process.platform === 'darwin'
    ? child.stderr.match(/(\d+)\s+maximum resident set size/)?.[1]
    : child.stderr.match(/Maximum resident set size \(kbytes\):\s+(\d+)/)?.[1];
  return {
    result: JSON.parse(child.stdout), elapsedMs,
    peakRssBytes: rss ? Number(rss) * (process.platform === 'darwin' ? 1 : 1024) : null,
  };
}

function digest(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

// Index rewrites can move a view within BIN. Compare its contents, not its offset.
function appearance(bytes) {
  const end = 20 + bytes.readUInt32LE(12);
  const doc = JSON.parse(bytes.subarray(20, end).toString());
  assert.equal(doc.buffers.length, 1);
  assert.equal(doc.buffers[0].uri, undefined);
  assert.equal(bytes.readUInt32LE(end + 4), 0x004e4942, 'Missing BIN');
  const bin = bytes.subarray(end + 8, end + 8 + bytes.readUInt32LE(end));
  function viewDigest(id) {
    const { byteOffset = 0, byteLength, byteStride } = doc.bufferViews[id];
    assert(byteOffset + byteLength <= bin.length);
    return { byteStride, hash: digest(bin.subarray(byteOffset, byteOffset + byteLength)) };
  }
  const images = (doc.images ?? []).map(({ bufferView, uri, mimeType }) => {
    if (uri === undefined) return { mimeType, ...viewDigest(bufferView) };
    assert(uri.startsWith('data:'), 'Expected embedded images');
    return { mimeType, hash: digest(uri) };
  });
  const primitives = doc.meshes.flatMap(mesh => mesh.primitives.map(({ attributes, material }) => ({
    material,
    streams: Object.fromEntries(Object.entries(attributes).map(([name, id]) => {
      const { bufferView, sparse, ...accessor } = doc.accessors[id];
      assert(!sparse, 'Sparse attributes are not supported by this benchmark');
      return [name, { ...accessor, ...viewDigest(bufferView) }];
    })),
  })));
  return { primitives, images, materials: doc.materials, textures: doc.textures, samplers: doc.samplers };
}

async function frame(browser, file) {
  return withEmbeddedStudio(binary, async origin => {
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, colorScheme: 'light' });
    try {
      await page.goto(origin);
      const [chooser] = await Promise.all([
        page.waitForEvent('filechooser'),
        page.getByRole('button', { name: 'Open model', exact: true }).click(),
      ]);
      await chooser.setFiles(file);
      await page.getByRole('radio', { name: 'Material view' }).waitFor();
      const canvas = page.getByLabel('Interactive 3D model preview').locator('canvas');
      const image = PNG.sync.read(await canvas.screenshot({
        // Capture only the WebGL surface. A notification can overlap the
        // canvas and otherwise turn the input filename into a pixel change.
        animations: 'disabled',
      }));
      assert(image.data.some((value, i) => value !== image.data[i % 4]), 'Blank preview');
      return image;
    } finally {
      await page.close();
    }
  });
}

function compareFrames(a, b) {
  assert.deepEqual([a.width, a.height], [b.width, b.height]);
  let changed = 0;
  for (let i = 0; i < a.data.length; i += 4) {
    const delta = channel => Math.abs(a.data[i + channel] - b.data[i + channel]);
    if (Math.max(delta(0), delta(1), delta(2)) > 18) changed++;
  }
  return changed / (a.width * a.height);
}

async function benchmark(browser, file, directory) {
  const original = await readFile(file);
  const source = run(directory, ['import', file]).result;
  const output = join(directory, 'optimized.glb');
  const { result, elapsedMs, peakRssBytes } = run(directory,
    ['process-mesh', source.id, '--operation', operation, '--output', output], true);
  const optimized = await readFile(output);
  const before = appearance(original);
  assert.deepEqual(appearance(optimized), before, 'Vertex streams, images or material bindings changed');
  const trianglesBefore = source.metadata.triangles;
  const trianglesAfter = result.asset.metadata.triangles;
  if (operation === 'render.optimize') assert.equal(trianglesAfter, trianglesBefore);
  else assert(trianglesAfter > 0 && trianglesAfter <= trianglesBefore);
  const changedPixelFraction = compareFrames(await frame(browser, file), await frame(browser, output));
  console.log(JSON.stringify({
    operation, file: basename(file), sha256: digest(original), elapsedMs, peakRssBytes,
    inputBytes: original.length, outputBytes: optimized.length,
    embeddedImages: before.images.length,
    uvStreams: before.primitives.flatMap(p => Object.keys(p.streams).filter(n => n.startsWith('TEXCOORD_'))).length,
    trianglesBefore, trianglesAfter, changedPixelFraction, report: result.report,
  }));
  assert(changedPixelFraction < 0.03, 'At least 3% of the viewport changed');
}

const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  for (const file of files) {
    const directory = await mkdtemp(join(tmpdir(), 'meshharbor-benchmark-'));
    try {
      await benchmark(browser, file, directory);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  }
} finally {
  await browser.close();
}
