import { ArrowsInIcon, BoundingBoxIcon, BroomIcon, CubeTransparentIcon, GaugeIcon, GridFourIcon, ImagesIcon, PackageIcon, PuzzlePieceIcon, SquaresFourIcon, type Icon } from '@phosphor-icons/react';
import type { Artifact, Asset, MeshOperationId } from './types';

export const DEFAULT_VOXEL_RESOLUTION = 96;
export const MIN_VOXEL_RESOLUTION = 16;
export const MAX_VOXEL_RESOLUTION = 160;

export interface MeshNumberField {
  name: string;
  label: string;
  min: number;
  max: number;
  step: '1' | 'any';
  initial: string;
  /** What an empty field means. Without it, a value is required. */
  emptyHint?: string;
}

export interface MeshChoiceField {
  name: string;
  label: string;
  choices: ReadonlyArray<{ value: string; label: string; description: string }>;
  initial: string;
}

const textureFormats = [
  { value: 'webp', label: 'WebP', description: 'Small downloads. Works in browsers and Blender; other viewers need EXT_texture_webp.' },
  { value: 'ktx2', label: 'KTX2', description: 'Also stays compressed in video memory. Needs a viewer with KHR_texture_basisu; Blender cannot open it.' },
  { value: 'original', label: 'Original format', description: 'Only shrinks textures. PNG and JPEG open everywhere.' },
];

export const meshParameterFields: Partial<Record<MeshOperationId, ReadonlyArray<MeshNumberField | MeshChoiceField>>> = {
  'mesh.prepare': [
    { name: 'preset', label: 'Preset', initial: 'web', choices: [
      { value: 'web', label: 'Web', description: 'One compressed GLB for browsers: up to 100,000 triangles and 2048 px WebP textures. Viewers need meshopt and WebP support.' },
      { value: 'game', label: 'Game engine', description: 'An uncompressed GLB for engine importers: up to 50,000 triangles, 2048 px textures in their original format, and three detail levels.' },
    ] },
    { name: 'target_triangles', label: 'Triangle limit', min: 1, max: 10_000_000, step: '1', initial: '',
      emptyHint: 'Leave empty to use the preset, which stops early to protect the shape. A limit you enter is always met.' },
    { name: 'texture_size', label: 'Largest texture side', min: 16, max: 8192, step: '1', initial: '2048' },
  ],
  'texture.optimize': [
    { name: 'format', label: 'Format', initial: 'webp', choices: textureFormats },
    { name: 'max_size', label: 'Largest side in pixels', min: 16, max: 8192, step: '1', initial: '2048' },
    { name: 'quality', label: 'Quality', min: 1, max: 100, step: '1', initial: '85' },
  ],
  'uv.unwrap': [
    { name: 'resolution', label: 'Atlas resolution', min: 64, max: 4096, step: '1', initial: '1024' },
    { name: 'padding', label: 'Chart padding', min: 0, max: 64, step: '1', initial: '8' },
  ],
  'render.optimize': [
    { name: 'overdraw_threshold', label: 'Overdraw threshold', min: 1, max: 1.5, step: 'any', initial: '1.05' },
  ],
};

export const meshOperationOptions: Array<{ id: MeshOperationId; title: string; label?: string; icon: Icon; description: string }> = [
  {
    id: 'mesh.prepare',
    title: 'Prepare for web or game',
    label: 'Prepare',
    icon: PackageIcon,
    description: 'Clean up, simplify, optimize textures and rendering, and pack the model in one job. Only the final version is saved.',
  },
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
    id: 'mesh.repart',
    title: 'Separate a part (experimental)',
    label: 'Separate a part',
    icon: PuzzlePieceIcon,
    description: 'Point at a part and GeoSAM2 cuts it from the rest of the model. UVs, materials, and textures stay the same. Requires a static GLB with one mesh and one material.',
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
    id: 'texture.optimize',
    title: 'Texture optimization',
    label: 'Textures',
    icon: ImagesIcon,
    description: 'Shrink large textures and store them in a smaller format. Geometry, materials, and animations stay the same.',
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
  const texturesEditable = isMesh && !asset.trashed && !compressed;
  return { isMesh, compressed, animated, deformable, texturesEditable, editable: texturesEditable && !animated && !deformable };
}

/** Texture edits leave the geometry alone, so they also accept animated models. */
export function toolAcceptsMesh(tool: string, mesh: ReturnType<typeof meshCapabilities>): boolean {
  return tool === 'texture.optimize' ? mesh.texturesEditable : mesh.editable;
}

/** The lower-detail files saved with a prepared model, nearest first. */
export function detailLevels(asset: Asset): Array<{ level: number; triangles: number | null; artifact: Artifact }> {
  const report = asset.metadata.report as { lods?: Array<{ artifact_kind?: string; triangles?: number }> } | undefined;
  return asset.artifacts.flatMap(artifact => {
    const level = Number(/^lod_(\d+)$/.exec(artifact.kind)?.[1]);
    if (!level) return [];
    const triangles = Array.isArray(report?.lods)
      ? report.lods.find(entry => entry.artifact_kind === artifact.kind)?.triangles : undefined;
    return [{ level, triangles: typeof triangles === 'number' ? triangles : null, artifact }];
  }).sort((left, right) => left.level - right.level);
}

export function studioOperationLabel(operation: string): string {
  switch (operation) {
    case 'mesh.simplify': return 'Optimize mesh';
    case 'mesh.repart_views': return 'Render part views';
    case 'image.matte': return 'Remove background';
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
    case 'runtime.pixal3d.install_camera': return 'Install camera estimation';
    case 'runtime.pixal3d.convert_naf': return 'Convert NAF checkpoint';
    case 'runtime.models.install': return 'Install model';
    case 'runtime.geosam2.install_backend': return 'Install GeoSAM2 backend';
    case 'runtime.geosam2.download_weights': return 'Download GeoSAM2 weights';
    default: return meshOperationOptions.find(tool => tool.id === operation)?.title ?? operation;
  }
}
