import { useRef, useState } from 'react';
import type { MeshHarborApi } from './api';
import type { StudioActivity } from './JobsPanel';
import { notify } from './notify';
import type { Artifact, Asset, ModelFormat } from './types';

const artifactExtensions: Record<string, string> = {
  'model/gltf-binary': '.glb', 'model/gltf+json': '.gltf', 'application/vnd.autodesk.fbx': '.fbx',
  'model/obj': '.obj', 'model/stl': '.stl', 'model/vnd.usdz+zip': '.usdz', 'model/3mf': '.3mf',
  'application/zip': '.zip', 'image/png': '.png', 'image/jpeg': '.jpg',
};

function artifactFilename(asset: Asset, artifact: Artifact): string {
  const stem = asset.name.replace(/\.[^.]+$/, '');
  if (artifact.kind === 'cloud_export') {
    return `${stem}${artifact.mime_type === 'model/gltf-binary' ? '-export' : ''}${artifactExtensions[artifact.mime_type] ?? ''}`;
  }
  return artifact.kind.startsWith('lod_') ? `${stem}-${artifact.kind.replace('_', '')}.glb` : `${stem}-quads.obj`;
}

/** Saves stored and converted files through the browser, one at a time. */
export function useAssetExport({ api, connected }: { api: MeshHarborApi; connected: boolean }) {
  const [downloading, setDownloading] = useState(false);
  const inFlight = useRef(false);
  const startedAt = useRef(0);

  async function download(load: () => Promise<{ blob: Blob; filename: string }>, label: string) {
    if (inFlight.current || !connected) return;
    inFlight.current = true;
    startedAt.current = Date.now();
    setDownloading(true);
    const startNotice = window.setTimeout(() => notify('info', 'Preparing export.', label), 500);
    try {
      const { blob, filename } = await load();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = filename;
      anchor.click();
      notify('success', `Export started: ${anchor.download}`);
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not download this asset.');
    } finally {
      window.clearTimeout(startNotice);
      inFlight.current = false;
      setDownloading(false);
    }
  }

  const activity: StudioActivity | null = downloading ? {
    title: 'Export asset',
    stage: 'Reading the local artifact',
    startedAt: startedAt.current,
  } : null;

  return {
    downloading, activity,
    /** Saves the asset itself, or another file stored with it. */
    save(asset: Asset, artifact?: Artifact) {
      const filename = artifact ? artifactFilename(asset, artifact) : asset.name;
      void download(async () => ({ blob: await (artifact ? api.downloadArtifact(artifact) : api.artifact(asset)), filename }), filename);
    },
    convert(asset: Asset, format: ModelFormat) {
      void download(() => api.exportModel(asset.id, format), asset.name);
    },
    saveArtifact(id: string) {
      if (!/^artifact_[a-z0-9_-]+$/i.test(id)) {
        notify('error', 'Enter a stored artifact ID starting with artifact_.');
        return;
      }
      void download(async () => {
        const blob = await api.downloadArtifactById(id);
        return { blob, filename: id + (artifactExtensions[blob.type] ?? '') };
      }, id);
    },
  };
}

export type AssetExport = ReturnType<typeof useAssetExport>;
