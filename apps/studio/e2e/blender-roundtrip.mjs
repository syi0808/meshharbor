// Optional: run with node, Blender and Python 3. No browser or engine needed.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { PNG } from 'pngjs';
import { texturedGlb } from './textured-glb.mjs';

const script = fileURLToPath(new URL('../../../crates/meshharbor/blender/export_asset.py', import.meta.url));

function convert(input, output) {
  execFileSync(process.env.BLENDER ?? 'blender', [
    '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1', '--python', script, '--', input, output,
  ], { timeout: 120_000, stdio: 'inherit' });
}

function readGlb(bytes) {
  const end = 20 + bytes.readUInt32LE(12);
  const json = JSON.parse(bytes.subarray(20, end));
  function pixels(texture) {
    const image = json.images[json.textures[texture.index].source];
    const view = json.bufferViews[image.bufferView];
    const start = end + 8 + (view.byteOffset ?? 0);
    return PNG.sync.read(bytes.subarray(start, start + view.byteLength)).data;
  }
  return new Map(json.materials.map(({ name, pbrMetallicRoughness: pbr }) => [name, {
    base: pixels(pbr.baseColorTexture), data: pixels(pbr.metallicRoughnessTexture),
    metallic: pbr.metallicFactor ?? 1, roughness: pbr.roughnessFactor ?? 1,
  }]));
}

function readObj(zip) {
  const files = JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', ['-c', `
import base64, json, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    print(json.dumps({n:base64.b64encode(z.read(n)).decode() for n in z.namelist()}))
`, zip]));
  const mtl = Buffer.from(files['panel.mtl'], 'base64').toString();
  return new Map(mtl.split(/^newmtl /m).slice(1).map(section => {
    const [name, ...entries] = section.trim().split(/\r?\n/);
    const fields = new Map(entries.map(entry => entry.split(/\s+/)));
    const pixels = key => PNG.sync.read(Buffer.from(files[fields.get(key).replaceAll('\\', '/')], 'base64')).data;
    return [name.replaceAll('_', ' '), {
      base: pixels('map_Kd'), metal: pixels('map_Pm'), rough: pixels('map_Pr'),
      metallic: Number(fields.get('Pm') ?? 1), roughness: Number(fields.get('Pr') ?? 1),
    }];
  }));
}

const directory = mkdtempSync(join(tmpdir(), 'meshharbor-pbr-'));
try {
  const glb = join(directory, 'panel.glb');
  const fbx = join(directory, 'panel.fbx');
  const back = join(directory, 'roundtrip.glb');
  writeFileSync(glb, texturedGlb());
  convert(glb, join(directory, 'panel.obj'));
  convert(glb, fbx);
  convert(fbx, back);
  const expected = readGlb(readFileSync(glb));
  for (const [format, materials] of [['OBJ', readObj(join(directory, 'panel.zip'))], ['FBX', readGlb(readFileSync(back))]]) {
    assert.equal(materials.size, 2);
    for (const [name, source] of expected) {
      const result = materials.get(name);
      assert.deepEqual(result.base, source.base);
      for (let i = 0; i < source.data.length; i += 4) {
        // OBJ and FBX can bake the scalar into a grayscale texture. Compare
        // effective values, not the number of images or scalar fields alone.
        const metal = result.data ? result.data[i + 2] : result.metal[i];
        const rough = result.data ? result.data[i + 1] : result.rough[i];
        assert.ok(Math.abs(metal * result.metallic - source.data[i + 2] * source.metallic) <= 1, format + ': metallic ' + name);
        assert.ok(Math.abs(rough * result.roughness - source.data[i + 1] * source.roughness) <= 1, format + ': roughness ' + name);
      }
    }
    console.log(format + ': both materials match the GLB within one 8-bit level.');
  }
} finally {
  rmSync(directory, { recursive: true, force: true });
}
