import type { Asset } from './types';

interface Transfer {
  controller: AbortController;
  promise: Promise<Blob>;
  readers: number;
}

// An immutable asset has one primary preview. Exports bypass this loader.
// Thumbnail capture waits on IndexedDB and a serial render queue, so also
// retain at most the selected asset briefly after its request completes.
export function createPreviewLoader(
  download: (asset: Asset, signal: AbortSignal) => Promise<Blob>,
  selected: () => string | null,
) {
  const active = new Map<string, Transfer>();
  let recent: { id: string; blob: Blob } | undefined;
  let expiry: ReturnType<typeof setTimeout>;

  function remember(id: string, blob: Blob) {
    if (id !== selected()) return;
    recent = { id, blob };
    clearTimeout(expiry);
    expiry = setTimeout(() => { recent = undefined; }, 2000);
  }

  function start(asset: Asset): Transfer {
    const { id } = asset;
    const controller = new AbortController();
    const promise = download(asset, controller.signal).then(blob => {
      if (!controller.signal.aborted) remember(id, blob);
      return blob;
    }).finally(() => {
      if (active.get(id)?.controller === controller) active.delete(id);
    });
    const transfer = { controller, promise, readers: 0 };
    active.set(id, transfer);
    return transfer;
  }

  const load = async (asset: Asset, signal?: AbortSignal): Promise<Blob> => {
    signal?.throwIfAborted();
    const { id } = asset;
    if (recent?.id === id) return recent.blob;
    const transfer = active.get(id) ?? start(asset);
    transfer.readers++;
    try {
      if (!signal) return await transfer.promise;
      return await new Promise<Blob>((resolve, reject) => {
        const abort = () => reject(signal.reason);
        signal.addEventListener('abort', abort, { once: true });
        transfer.promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
      });
    } finally {
      if (--transfer.readers === 0 && active.get(id) === transfer) {
        active.delete(id);
        transfer.controller.abort();
      }
    }
  };

  // For a newly accepted, byte-preserving import the browser already owns
  // the source. Use its immutable Blob view, never this path for exports.
  return Object.assign(load, {
    rememberImport(asset: Asset, file: File) {
      if (asset.byte_size === file.size && !asset.source_asset_id) {
        remember(asset.id, file.slice(0, file.size, asset.mime_type));
      }
    },
  });
}
