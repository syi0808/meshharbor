import { ArrowsInIcon, BoundingBoxIcon, BroomIcon, CubeTransparentIcon, GaugeIcon, GridFourIcon, SquaresFourIcon, type Icon } from '@phosphor-icons/react';
import type { Asset, MeshOperationId } from './types';

export const DEFAULT_VOXEL_RESOLUTION = 96;
export const MIN_VOXEL_RESOLUTION = 16;
export const MAX_VOXEL_RESOLUTION = 160;
export const meshParameterFields = {
  'uv.unwrap': [
    { name: 'resolution', label: 'Atlas resolution', min: 64, max: 4096, step: '1', initial: '1024' },
    { name: 'padding', label: 'Chart padding', min: 0, max: 64, step: '1', initial: '8' },
  ],
  'render.optimize': [
    { name: 'overdraw_threshold', label: 'Overdraw threshold', min: 1, max: 1.5, step: 'any', initial: '1.05' },
  ],
} as const;

export const meshOperationOptions: Array<{ id: MeshOperationId; title: string; label?: string; icon: Icon; description: string }> = [
  {
    id: 'mesh.retopology_lato2',
    title: 'Mesh to Mesh',
    icon: SquaresFourIcon,
    description: 'Rebuild a closed triangle mesh with LATO.2 and rebake the original colors. Requires a static GLB with one indexed primitive and an embedded PNG base-color map.',
  },
  {
    id: 'mesh.retopology',
    title: 'Quad retopology (experimental)',
    label: 'Retopology',
    icon: GridFourIcon,
    description: 'Build a quad mesh with QuadriFlow. Supported PNG base color and metallic/roughness maps appear only in the GLB preview; the quad OBJ is geometry-only.',
  },
  {
    id: 'mesh.cleanup',
    title: 'Cleanup',
    icon: BroomIcon,
    description: 'Remove invalid and duplicate faces, then reduce redundant triangles within a small shape and UV error tolerance. No triangle target is needed.',
  },
  {
    id: 'mesh.voxel_remesh',
    title: 'Voxel Remesh',
    icon: CubeTransparentIcon,
    description: 'Rebuild one indexed triangle mesh as a closed surface. Fine details can change. The new version contains geometry only; UVs, materials, and textures stay on the source.',
  },
  {
    id: 'uv.unwrap',
    title: 'UV atlas rebake',
    icon: BoundingBoxIcon,
    description: 'Lay out a new UV atlas and copy the existing embedded PNG base color and metallic/roughness into it. This works on one supported primitive and does not transfer detail from a different mesh.',
  },
  {
    id: 'render.optimize',
    title: 'Render optimization',
    icon: GaugeIcon,
    description: 'Reorder triangles so the GPU can reuse vertices and avoid shading hidden pixels. The shape and triangle count stay the same; blended triangles keep their order.',
  },
  {
    id: 'mesh.compress',
    title: 'Compression',
    icon: ArrowsInIcon,
    description: 'Shrink geometry with KHR_meshopt_compression. Other viewers need a compatible decoder.',
  },
];

/** What a selected asset allows the mesh tools to do. */
export function meshCapabilities(asset: Asset | null) {
  const isMesh = asset?.mime_type === 'model/gltf-binary';
  const compressed = isMesh && (asset.metadata.compressed === true || asset.metadata.operation === 'mesh.compress');
  const animated = isMesh && asset.metadata.has_animations === true;
  const deformable = isMesh && (asset.metadata.has_skins === true || asset.metadata.has_morph_targets === true);
  return { isMesh, compressed, animated, deformable, editable: isMesh && !asset.trashed && !compressed && !animated && !deformable };
}

export function studioOperationLabel(operation: string): string {
  switch (operation) {
    case 'mesh.simplify': return 'Optimize mesh';
    case 'mesh.separate_parts': return 'Connected parts (retired)';
    case 'model.generate':
    case 'image.generate': return 'Generate model';
    case 'uv.unwrap': return 'Unwrap UVs';
    case 'runtime.environment.setup': return 'Set up environment';
    case 'runtime.pixal3d.setup': return 'Set up MLX';
    case 'runtime.pixal3d.install_models': return 'Download MLX models';
    case 'runtime.pixal3d.cuda_setup': return 'Set up CUDA';
    case 'runtime.pixal3d.cuda_install_models': return 'Download CUDA models';
    case 'runtime.pixal3d.cuda_install_multiview': return 'Install multiview weights';
    case 'runtime.pixal3d.convert_naf': return 'Convert NAF checkpoint';
    case 'runtime.models.install': return 'Install model';
    case 'runtime.geosam2.install_backend': return 'Install GeoSAM2 backend';
    case 'runtime.geosam2.download_weights': return 'Download GeoSAM2 weights';
    default: return meshOperationOptions.find(tool => tool.id === operation)?.title ?? operation;
  }
}
