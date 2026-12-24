import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { previewFrameFromBounds } from './preview-camera';
import { isLocalPreviewResource } from './preview-display';

const primitiveIndices = new WeakMap<THREE.Mesh, number>();

/** The position of a mesh among all primitives of its GLB. */
export function previewPrimitiveIndex(mesh: THREE.Mesh): number | undefined {
  return primitiveIndices.get(mesh);
}

/** The renderer is only asked for if the model has GPU-compressed textures. */
export async function loadPreviewModel(blob: Blob, signal: AbortSignal, renderer: () => THREE.WebGLRenderer) {
  signal.throwIfAborted();
  const buffer = await blob.arrayBuffer();
  signal.throwIfAborted();
  const manager = new THREE.LoadingManager();
  if (blob.type === 'application/vnd.autodesk.fbx') {
    const { FBXLoader } = await import('three/addons/loaders/FBXLoader.js');
    signal.throwIfAborted();
    const embeddedUrls = new Set<string>();
    const releaseUrls = () => {
      for (const url of embeddedUrls) URL.revokeObjectURL(url);
      embeddedUrls.clear();
    };
    // FBX parse returns before its embedded images finish. Hold a manager
    // item during parsing so untextured models finish too, and both the
    // on-demand viewport and the one-shot thumbnail see the final maps.
    const loaded = new Promise<void>(resolve => { manager.onLoad = resolve; });
    manager.itemStart('fbx');
    manager.setURLModifier(url => {
      if (isLocalPreviewResource(url, window.location.origin)) {
        if (url.startsWith('blob:')) embeddedUrls.add(url);
        return url;
      }
      // Skip external texture references instead of skipping the entire FBX mesh.
      return 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';
    });
    try {
      const model = new FBXLoader(manager).parse(buffer, '');
      manager.itemEnd('fbx');
      await loaded;
      if (signal.aborted) {
        disposePreviewModel(model);
        signal.throwIfAborted();
      }
      return model;
    } finally {
      releaseUrls();
    }
  }
  const { extensionsUsed } = readEmbeddedGlb(buffer);
  manager.setURLModifier((url) => {
    if (isLocalPreviewResource(url, window.location.origin)) return url;
    throw new Error('External GLB resources are blocked in local preview. Embed textures and buffers in the GLB first.');
  });
  const loader = new GLTFLoader(manager);
  loader.setMeshoptDecoder(MeshoptDecoder);
  if (extensionsUsed?.includes('KHR_texture_basisu')) {
    const { ktx2TextureLoader } = await import('./ktx2-textures');
    signal.throwIfAborted();
    loader.setKTX2Loader(await ktx2TextureLoader(renderer()));
    signal.throwIfAborted();
  }
  const { scene, parser } = await loader.parseAsync(buffer, '');
  if (signal.aborted) {
    disposePreviewModel(scene);
    signal.throwIfAborted();
  }
  const firstPrimitives: number[] = [];
  let primitiveCount = 0;
  for (const mesh of (parser.json as { meshes?: Array<{ primitives: unknown[] }> }).meshes ?? []) {
    firstPrimitives.push(primitiveCount);
    primitiveCount += mesh.primitives.length;
  }
  scene.traverse(node => {
    if (!(node instanceof THREE.Mesh)) return;
    const association = parser.associations.get(node);
    if (association && 'primitives' in association && typeof association.primitives === 'number') {
      primitiveIndices.set(node, (firstPrimitives[association.meshes ?? 0] ?? 0) + association.primitives);
    }
  });
  return scene;
}

function readEmbeddedGlb(buffer: ArrayBuffer) {
  const view = new DataView(buffer);
  if (view.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2) {
    throw new Error('Preview requires a valid GLB version 2 file.');
  }
  const jsonLength = view.getUint32(12, true);
  if (view.getUint32(16, true) !== 0x4e4f534a || 20 + jsonLength > view.byteLength) {
    throw new Error('The GLB JSON chunk is invalid.');
  }
  const jsonBytes = new Uint8Array(buffer, 20, jsonLength);
  let document: { buffers?: Array<{ uri?: string }>; images?: Array<{ uri?: string }>; extensionsUsed?: string[] };
  try {
    document = JSON.parse(new TextDecoder().decode(jsonBytes)) as typeof document;
  } catch {
    throw new Error('The GLB JSON chunk could not be read.');
  }
  const externalResource = [...(document.buffers ?? []), ...(document.images ?? [])]
    .some((resource) => resource.uri !== undefined && !resource.uri.startsWith('data:'));
  if (externalResource) {
    throw new Error('This GLB references external buffers or textures. The local preview blocks external requests; embed those resources first.');
  }
  return document;
}

export function createPreviewScene(background = '#202020') {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(background);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a928b, 2.1));
  const key = new THREE.DirectionalLight(0xffffff, 2.4);
  key.position.set(4, 6, 5);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xc9ddff, 1.2);
  fill.position.set(-4, 2, -3);
  scene.add(fill);
  return scene;
}

export function configurePreviewRenderer(renderer: THREE.WebGLRenderer) {
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
}

export function frameFromObject(model: THREE.Object3D) {
  const bounds = new THREE.Box3().setFromObject(model);
  if (bounds.isEmpty()) return null;
  const { min, max } = bounds;
  return previewFrameFromBounds({ min: [min.x, min.y, min.z], max: [max.x, max.y, max.z] });
}

export function disposePreviewModel(group: THREE.Group) {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  const bitmaps = new Set<ImageBitmap>();
  group.traverse(node => {
    if (!(node instanceof THREE.Mesh || node instanceof THREE.Line || node instanceof THREE.Points)) return;
    geometries.add(node.geometry);
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
      materials.add(material);
    }
  });
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) {
    for (const value of Object.values(material)) {
      if (value instanceof THREE.Texture) textures.add(value);
    }
    material.dispose();
  }
  for (const texture of textures) {
    if (typeof ImageBitmap !== 'undefined' && texture.image instanceof ImageBitmap) bitmaps.add(texture.image);
    texture.dispose();
  }
  for (const bitmap of bitmaps) bitmap.close();
}
