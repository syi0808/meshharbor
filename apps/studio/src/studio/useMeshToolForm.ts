import { useState } from 'react';
import type { MeshHarborApi } from './api';
import { DEFAULT_VOXEL_RESOLUTION, MAX_VOXEL_RESOLUTION, meshParameterFields, MIN_VOXEL_RESOLUTION } from './mesh-tools';
import type { Asset, MeshOperationId, MeshParameters } from './types';
import { useRepart } from './useRepart';
import { useRetopologyPreflight } from './useRetopologyPreflight';
import type { Inspector } from './workbench-state';

const MAX_TRIANGLES = 10_000_000;

/** Settings of the mesh tools. They are kept while the user switches between tools. */
export function useMeshToolForm({ api, tool, asset, editable, checkInput, canRepart }: {
  api: MeshHarborApi;
  tool: Inspector;
  asset: Asset | null;
  editable: boolean;
  /** Whether the engine is free to check the input of the open tool. */
  checkInput: boolean;
  canRepart: boolean;
}) {
  const [targetTriangles, setTargetTriangles] = useState(4000);
  const [maxErrorDraft, setMaxErrorDraft] = useState('0.02');
  const [quadTargetEnabled, setQuadTargetEnabled] = useState(false);
  const [targetQuads, setTargetQuads] = useState('10000');
  const [voxelResolutionDraft, setVoxelResolutionDraft] = useState(String(DEFAULT_VOXEL_RESOLUTION));
  const [parameterDrafts, setParameterDrafts] = useState<Record<string, string>>({});

  const triangleCount = Number(asset?.metadata.triangles ?? 0);
  const triangleInputMax = triangleCount ? Math.min(MAX_TRIANGLES, triangleCount - 1) : MAX_TRIANGLES;
  const triangleSliderMax = Math.max(2, triangleCount ? triangleInputMax : 20_000);
  const validTriangleLimit = Number.isInteger(targetTriangles) && targetTriangles >= 1 && targetTriangles <= triangleInputMax;
  const maxError = Number(maxErrorDraft);
  const validMaxError = maxErrorDraft !== '' && Number.isFinite(maxError) && maxError >= 0 && maxError <= 1;

  const requestedQuads = quadTargetEnabled ? Number(targetQuads) : undefined;
  const validQuadTarget = requestedQuads === undefined
    || (Number.isInteger(requestedQuads) && requestedQuads >= 4 && requestedQuads <= 50000);
  const { checking: checkingInput, report: inputCheck } = useRetopologyPreflight(api,
    tool === 'mesh.retopology' && checkInput && validQuadTarget && editable && asset ? asset.id : null, requestedQuads);

  const repart = useRepart(api, editable && asset ? asset.id : null, tool === 'mesh.repart' && checkInput && canRepart);

  const voxelResolution = Number(voxelResolutionDraft);
  const validVoxelResolution = Number.isInteger(voxelResolution)
    && voxelResolution >= MIN_VOXEL_RESOLUTION && voxelResolution <= MAX_VOXEL_RESOLUTION;

  const fields = tool === 'generation' || tool === 'optimize' ? [] : meshParameterFields[tool] ?? [];
  const parameters = fields.map(field => {
    const draft = parameterDrafts[field.name] ?? field.initial;
    if ('choices' in field) return { ...field, draft, value: draft, valid: true };
    if (draft === '' && field.emptyHint) return { ...field, draft, value: undefined, valid: true };
    const value = Number(draft);
    const valid = draft !== '' && Number.isFinite(value) && value >= field.min && value <= field.max
      && (field.step !== '1' || Number.isInteger(value));
    return { ...field, draft, value, valid };
  });

  return {
    targetTriangles, setTargetTriangles, triangleInputMax, triangleSliderMax, validTriangleLimit,
    maxErrorDraft, setMaxErrorDraft, maxError, validMaxError,
    quadTargetEnabled, setQuadTargetEnabled, targetQuads, setTargetQuads, validQuadTarget, checkingInput, inputCheck,
    voxelResolutionDraft, setVoxelResolutionDraft, validVoxelResolution,
    repart,
    parameters,
    setParameter(name: string, draft: string) { setParameterDrafts(current => ({ ...current, [name]: draft })); },
    /** Whether the tool's own settings allow a run. */
    ready: tool === 'mesh.retopology' ? inputCheck !== null
      : tool === 'mesh.voxel_remesh' ? validVoxelResolution : parameters.every(field => field.valid),
    /** The entered settings of a tool, as the engine expects them. */
    parametersFor(operation: MeshOperationId): MeshParameters {
      if (operation === 'mesh.voxel_remesh') return { resolution: voxelResolution };
      if (operation === 'mesh.retopology') return requestedQuads === undefined ? {} : { target_quads: requestedQuads };
      return Object.fromEntries(parameters.flatMap(field => field.value === undefined ? [] : [[field.name, field.value]]));
    },
  };
}

export type MeshToolForm = ReturnType<typeof useMeshToolForm>;
