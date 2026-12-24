/// <reference types="vite/client" />
import type { WebGLRenderer } from 'three';
import type { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import transcoderScript from 'three/addons/libs/basis/basis_transcoder.js?url';
import { withoutDynamicCode } from './basis-transcoder';
import transcoderBinary from 'three/addons/libs/basis/basis_transcoder.wasm?url';

let loader: Promise<KTX2Loader> | undefined;

/** One loader for all previews, because each keeps its own transcoder workers. */
export function ktx2TextureLoader(renderer: WebGLRenderer): Promise<KTX2Loader> {
  loader ??= (async () => {
    const [{ LoadingManager }, { KTX2Loader }, script] = await Promise.all([
      import('three'), import('three/addons/loaders/KTX2Loader.js'),
      fetch(transcoderScript).then(response => {
        if (!response.ok) throw new Error('The texture decoder could not be loaded.');
        return response.text();
      }),
    ]);
    const patchedScript = URL.createObjectURL(new Blob([withoutDynamicCode(script)], { type: 'text/javascript' }));
    // The loader asks for fixed file names.
    const manager = new LoadingManager();
    manager.setURLModifier(url => url === 'basis_transcoder.js' ? patchedScript
      : url === 'basis_transcoder.wasm' ? transcoderBinary : url);
    return new KTX2Loader(manager).setWorkerLimit(2).detectSupport(renderer);
  })();
  loader.catch(() => { loader = undefined; });
  return loader;
}
