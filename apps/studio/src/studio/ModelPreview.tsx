import { Button } from '@/components/ui/button';
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyTitle } from '@/components/ui/empty';
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select';
import { Spinner } from '@/components/ui/spinner';
import { Toggle } from '@/components/ui/toggle';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { cn } from '@/lib/utils';
import { CornersOutIcon } from '@phosphor-icons/react';
import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { applyPreviewMaterial, applyPreviewPartIsolation, applyPreviewPartMaterials, restorePreviewMaterials, separatedPartInfo } from './preview-display';
import { configurePreviewRenderer, createPreviewScene, disposePreviewModel, frameFromObject, loadPreviewModel, previewPrimitiveIndex } from './preview-model';
import {
  shouldPreserveComparisonCamera,
  shouldPreserveSourceTransition,
  viewStepForKey,
  type PreviewFrame,
} from './preview-camera';
import type { Asset } from './types';
import type { StudioTheme } from './theme';
import { useRetryAfterReconnect } from './useRetryAfterReconnect';

const MAX_CANONICAL_SOURCE_FRAMES = 64;
const PART_CLICK_RADIUS = 4;
const canonicalSourceFrameCache = new Map<string, PreviewFrame>();
const viewportLayout = 'relative isolate min-h-0 min-w-0 flex-1 overflow-hidden bg-muted dark:bg-neutral-800';
type PreviewMode = 'material' | 'solid' | 'wireframe' | 'parts';

interface PreviewDisplay {
  meshes: THREE.Mesh[];
  originalMaterials: Map<THREE.Mesh, THREE.Material | THREE.Material[]>;
  wireframe: THREE.MeshBasicMaterial;
  solid: THREE.MeshStandardMaterial;
  parts?: {
    meshParts: Map<THREE.Mesh, number>;
    palette: THREE.MeshStandardMaterial[];
    dimmed: THREE.MeshStandardMaterial;
    originalVisibility: Map<THREE.Mesh, boolean>;
  };
}

function disposeDisplay(preview: PreviewDisplay) {
  restorePreviewMaterials(preview.originalMaterials);
  preview.wireframe.dispose();
  preview.solid.dispose();
  if (preview.parts) {
    applyPreviewPartIsolation(preview.parts.meshParts, null, preview.parts.originalVisibility);
    preview.parts.dimmed.dispose();
    preview.parts.palette.forEach(material => material.dispose());
  }
}

interface PartPress {
  pointerId: number;
  assetId: string;
  clientX: number;
  clientY: number;
}

function movedBeyondPartClick(press: PartPress, event: PointerEvent) {
  return (press.clientX - event.clientX) ** 2 + (press.clientY - event.clientY) ** 2 > PART_CLICK_RADIUS ** 2;
}

function canPickWithPointer(event: PointerEvent) {
  return event.isPrimary && event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey;
}

function isVisibleInPreview(mesh: THREE.Object3D) {
  for (let node: THREE.Object3D | null = mesh; node; node = node.parent) {
    if (!node.visible) return false;
  }
  return true;
}

export interface PreviewComparison {
  /** Stable, pair-specific identity. Keep it unchanged when switching sides. */
  groupId: string;
  /** The original asset is also the canonical source of comparison bounds. */
  sourceAsset: Asset;
  resultAssetId: string;
  side: 'source' | 'result';
}

interface Props {
  asset: Asset | null;
  loadModel: (asset: Asset, signal?: AbortSignal) => Promise<Blob>;
  onError: (message: string) => void;
  comparison?: PreviewComparison | null;
  theme: StudioTheme;
}

export function ModelPreview(props: Props) {
  if (props.asset?.kind === 'image') return <ImagePreview {...props} asset={props.asset} />;
  return <MeshPreview {...props} />;
}

function ImagePreview({ asset, loadModel, onError }: Props & { asset: Asset }) {
  // Tie the picture to its asset: a slow or failed load must never leave the
  // previous image on screen under the new asset's name.
  const [preview, setPreview] = useState<{ id: string; url: string | null } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const current = preview?.id === asset.id ? preview : null;
  useRetryAfterReconnect(current?.url === null, () => setAttempt(count => count + 1));

  useEffect(() => {
    const controller = new AbortController();
    let url: string | undefined;
    setPreview(null);
    void loadModel(asset, controller.signal).then(blob => {
      if (controller.signal.aborted) return;
      url = URL.createObjectURL(blob);
      setPreview({ id: asset.id, url });
    }).catch((error: unknown) => {
      if (controller.signal.aborted) return;
      setPreview({ id: asset.id, url: null });
      onError(error instanceof Error ? error.message : 'Could not load the image.');
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [asset.id, attempt, loadModel, onError]);

  return (
    <div className={viewportLayout}>
      <div className="absolute inset-0 grid place-items-center overflow-hidden p-6">
        {current?.url && <img src={current.url} alt={`Preview of ${asset.name}`} className="max-h-full max-w-full object-contain" />}
      </div>
      {!current && <PreviewLoading>Loading image…</PreviewLoading>}
      {current?.url === null && <PreviewFailed onRetry={() => setAttempt(count => count + 1)} />}
      <p className="absolute right-4 bottom-4 text-xs text-muted-foreground">Source image · stays on this device</p>
    </div>
  );
}

function PreviewFailed({ onRetry }: { onRetry: () => void }) {
  return <Empty className="absolute inset-0">
    <EmptyHeader>
      <EmptyTitle>Preview unavailable</EmptyTitle>
      <EmptyDescription>The file could not be loaded or displayed.</EmptyDescription>
    </EmptyHeader>
    <EmptyContent><Button variant="outline" size="sm" onClick={onRetry}>Retry preview</Button></EmptyContent>
  </Empty>;
}

function PreviewLoading({ children }: { children: string }) {
  return <div className="absolute inset-0 grid place-items-center" role="status">
    <span className="inline-flex items-center gap-2 rounded-md border bg-popover px-3 py-2 text-xs text-popover-foreground">
      <Spinner aria-hidden="true" /> {children}
    </span>
  </div>;
}

function MeshPreview({ asset, loadModel, onError, comparison, theme }: Props) {
  const invalidate = useRef<(() => void) | null>(null);
  const hostRef = useRef<HTMLDivElement>(null);
  const keyboardHelpId = useId();
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const currentModelRef = useRef<THREE.Group | null>(null);
  const frameRef = useRef<PreviewFrame | null>(null);
  const currentAssetIdRef = useRef<string | null>(null);
  const activeComparisonGroupRef = useRef<string | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const onErrorRef = useRef(onError);
  const displayRef = useRef<PreviewDisplay | null>(null);
  const partPress = useRef<PartPress | null>(null);
  const [loading, setLoading] = useState(false);
  const [failedId, setFailedId] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  useRetryAfterReconnect(asset !== null && failedId === asset.id, () => setAttempt(count => count + 1));
  const [modelReady, setModelReady] = useState(false);
  const [display, setDisplay] = useState<PreviewMode>('material');
  const [parts, setParts] = useState<{ assetId: string; count: number; grouped: boolean } | null>(null);
  const [partSelection, setPartSelection] = useState<{ assetId: string; index: number; isolated: boolean } | null>(null);
  const visibleParts = parts && parts.assetId === asset?.id ? parts : null;
  const activePartSelection = partSelection?.assetId === visibleParts?.assetId ? partSelection : null;
  const focusedPart = activePartSelection?.index ?? null;
  const visibleDisplay = display === 'parts' && !visibleParts ? 'material' : display;
  const partsMode = visibleDisplay === 'parts';
  const isolatedPart = partsMode && activePartSelection?.isolated ? focusedPart : null;
  const [rendererUnavailable, setRendererUnavailable] = useState(false);

  useEffect(() => { onErrorRef.current = onError; }, [onError]);

  // Keep one renderer and one set of controls alive while the viewed asset changes.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const scene = createPreviewScene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.01, 1000);
    camera.position.set(3.6, 2.5, 4.2);
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      // WebGL is an optional preview capability; its failure must not block local asset work.
      setRendererUnavailable(true);
      return;
    }
    setRendererUnavailable(false);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    configurePreviewRenderer(renderer);
    host.replaceChildren(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.1;
    controls.maxDistance = 300;

    rendererRef.current = renderer;
    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;

    let visible = false;
    let frame: number | null = null;
    // OrbitControls emits change during damping. Let the next update
    // schedule another frame only while the camera is still moving.
    const requestRender = () => {
      if (!visible || frame !== null) return;
      frame = requestAnimationFrame(() => {
        frame = null;
        if (!visible) return;
        controls.update();
        renderer.render(scene, camera);
      });
    };
    invalidate.current = requestRender;
    controls.addEventListener('change', requestRender);
    renderer.domElement.addEventListener('webglcontextrestored', requestRender);
    const resize = () => {
      const width = host.clientWidth;
      const height = host.clientHeight;
      visible = width > 0 && height > 0;
      if (!visible) return;
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      requestRender();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();

    return () => {
      invalidate.current = null;
      if (frame !== null) cancelAnimationFrame(frame);
      controls.removeEventListener('change', requestRender);
      renderer.domElement.removeEventListener('webglcontextrestored', requestRender);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
      const preview = displayRef.current;
      if (preview) {
        disposeDisplay(preview);
        displayRef.current = null;
      }
      if (currentModelRef.current) {
        scene.remove(currentModelRef.current);
        disposePreviewModel(currentModelRef.current);
        currentModelRef.current = null;
      }
      rendererRef.current = null;
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      currentAssetIdRef.current = null;
      activeComparisonGroupRef.current = null;
      host.replaceChildren();
      // dispose() keeps the context until garbage collection. Browsers cap live
      // contexts and evict the oldest, which would be the thumbnail renderer's.
      renderer.forceContextLoss();
    };
  }, []);

  useEffect(() => {
    if (sceneRef.current) sceneRef.current.background = new THREE.Color(theme === 'dark' ? '#202020' : '#eeeeef');
    invalidate.current?.();
  }, [theme]);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    const scene = sceneRef.current;
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    const preview = displayRef.current;
    partPress.current = null;
    if (preview) {
      disposeDisplay(preview);
      displayRef.current = null;
    }
    frameRef.current = null;
    if (currentModelRef.current && scene) {
      scene.remove(currentModelRef.current);
      disposePreviewModel(currentModelRef.current);
      currentModelRef.current = null;
    }
    invalidate.current?.();
    setModelReady(false);
    setParts(null);
    setLoading(false);
    setFailedId(null);

    if (!asset || asset.kind !== 'mesh' || !scene || !camera || !controls) {
      currentAssetIdRef.current = null;
      activeComparisonGroupRef.current = null;
      return () => controller.abort();
    }

    const validComparison = comparisonForAsset(asset, comparison);
    const previousAssetId = currentAssetIdRef.current;
    const previousGroupId = activeComparisonGroupRef.current;
    const preserveCamera = validComparison !== null && (
      shouldPreserveComparisonCamera(previousGroupId, validComparison.groupId)
      || shouldPreserveSourceTransition(previousAssetId, validComparison.sourceAsset.id)
    );
    if (!preserveCamera) {
      activeComparisonGroupRef.current = null;
      setDisplay('material');
    }
    setLoading(true);

    const loadScene = async (source: Asset) => loadPreviewModel(await loadModel(source, signal), signal, () => {
      if (!rendererRef.current) throw new Error('The 3D preview is unavailable.');
      return rendererRef.current;
    });

    void (async () => {
      let model: THREE.Group | null = null;
      let sourceFrame: PreviewFrame | null = null;
      try {
        const sourceFrameKey = validComparison ? canonicalSourceFrameKey(validComparison.sourceAsset) : null;
        if (validComparison && !sourceFrame && sourceFrameKey) {
          sourceFrame = canonicalSourceFrameCache.get(sourceFrameKey) ?? null;
        }

        if (validComparison && !sourceFrame && asset.id !== validComparison.sourceAsset.id) {
          const sourceModel = await loadScene(validComparison.sourceAsset);
          sourceFrame = frameFromObject(sourceModel);
          disposePreviewModel(sourceModel);
          if (!sourceFrame) throw new Error('The original GLB has no finite, non-degenerate preview bounds.');
        }
        if (signal.aborted) return;

        model = await loadScene(asset);
        if (signal.aborted) {
          disposePreviewModel(model);
          return;
        }

        const modelFrame = frameFromObject(model);
        const frame = sourceFrame ?? modelFrame;
        if (!frame) throw new Error('The model has no finite, non-degenerate preview bounds.');
        if (validComparison && sourceFrameKey) cacheCanonicalSourceFrame(sourceFrameKey, frame);
        const origin = validComparison ? frame.origin : modelFrame?.origin ?? frame.origin;
        model.position.sub(new THREE.Vector3(...origin));

        const meshes: THREE.Mesh[] = [];
        model.traverse((node) => {
          if (node instanceof THREE.Mesh) meshes.push(node);
        });
        const nextPreview: PreviewDisplay = {
          meshes,
          originalMaterials: new Map<THREE.Mesh, THREE.Material | THREE.Material[]>(),
          wireframe: new THREE.MeshBasicMaterial({ color: '#a7c7ba', wireframe: true, toneMapped: false }),
          solid: new THREE.MeshStandardMaterial({ color: '#a6a6a6', roughness: 0.82 }),
        };
        const partInfo = separatedPartInfo(asset.metadata);
        if (partInfo) {
          const meshParts = new Map<THREE.Mesh, number>();
          for (const mesh of meshes) {
            const index = previewPrimitiveIndex(mesh);
            if (index !== undefined && index >= 0 && index < partInfo.count) meshParts.set(mesh, index);
          }
          if (meshParts.size === meshes.length && new Set(meshParts.values()).size === partInfo.count) {
            const flatShading = meshes.some(mesh => !mesh.geometry.hasAttribute('normal'));
            nextPreview.parts = {
              meshParts,
              palette: Array.from({ length: partInfo.count }, (_, index) => new THREE.MeshStandardMaterial({
                color: new THREE.Color().setHSL((0.035 + index * 0.61803398875) % 1, 0.72, 0.49, THREE.SRGBColorSpace),
                roughness: 0.8,
                side: THREE.DoubleSide,
                flatShading,
              })),
              dimmed: new THREE.MeshStandardMaterial({ color: '#494d53', roughness: 0.85, side: THREE.DoubleSide, flatShading }),
              originalVisibility: new Map(),
            };
            setParts({ assetId: asset.id, ...partInfo });
          }
        }
        displayRef.current = nextPreview;
        frameRef.current = frame;
        currentModelRef.current = model;
        currentAssetIdRef.current = asset.id;
        scene.add(model);
        invalidate.current?.();

        if (!preserveCamera) fitCameraToFrame(camera, controls, frame);
        activeComparisonGroupRef.current = validComparison?.groupId ?? null;
        setModelReady(meshes.length > 0);
      } catch (error: unknown) {
        if (model && currentModelRef.current !== model) disposePreviewModel(model);
        if (!signal.aborted) {
          setFailedId(asset.id);
          onErrorRef.current(error instanceof Error ? error.message : 'Could not load the asset.');
        }
      } finally {
        if (!signal.aborted) setLoading(false);
      }
    })();

    return () => controller.abort();
  }, [
    asset?.id,
    asset?.kind,
    attempt,
    loadModel,
    comparison?.groupId,
    comparison?.sourceAsset.id,
    comparison?.sourceAsset.sha256,
    comparison?.resultAssetId,
    comparison?.side,
  ]);

  useEffect(() => {
    const preview = displayRef.current;
    if (!preview) return;
    restorePreviewMaterials(preview.originalMaterials);
    if (preview.parts) {
      applyPreviewPartIsolation(preview.parts.meshParts, isolatedPart, preview.parts.originalVisibility);
    }
    if (partsMode && preview.parts) {
      applyPreviewPartMaterials(preview.parts.meshParts, preview.parts.palette, preview.parts.dimmed, focusedPart, preview.originalMaterials);
    } else if (visibleDisplay === 'solid' || visibleDisplay === 'wireframe') {
      applyPreviewMaterial(preview.meshes, preview[visibleDisplay], preview.originalMaterials);
    }
    invalidate.current?.();
  }, [asset?.id, visibleDisplay, partsMode, focusedPart, isolatedPart, modelReady]);

  function selectPart(assetId: string, index: number | null) {
    setPartSelection(previous => index === null ? null : {
      assetId,
      index,
      isolated: previous?.assetId === assetId && previous.isolated,
    });
  }

  function beginPartPress(event: PointerEvent<HTMLDivElement>) {
    partPress.current = partsMode && visibleParts && canPickWithPointer(event)
      ? { assetId: visibleParts.assetId, pointerId: event.pointerId, clientX: event.clientX, clientY: event.clientY }
      : null;
  }

  function trackPartPress(event: PointerEvent<HTMLDivElement>) {
    const press = partPress.current;
    if (press?.pointerId === event.pointerId && movedBeyondPartClick(press, event)) partPress.current = null;
  }

  function finishPartPress(event: PointerEvent<HTMLDivElement>) {
    const press = partPress.current;
    if (!press || press.pointerId !== event.pointerId) return;
    partPress.current = null;
    const camera = cameraRef.current;
    const preview = displayRef.current?.parts;
    if (!partsMode || press.assetId !== visibleParts?.assetId || !preview || !camera
      || !canPickWithPointer(event) || movedBeyondPartClick(press, event)) return;

    const { left, top, width, height } = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - left) / width;
    const y = (event.clientY - top) / height;
    if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return;

    const raycaster = new THREE.Raycaster();
    currentModelRef.current?.updateWorldMatrix(true, true);
    camera.updateMatrixWorld();
    raycaster.setFromCamera(new THREE.Vector2(2 * x - 1, 1 - 2 * y), camera);
    const meshes = Array.from(preview.meshParts.keys()).filter(isVisibleInPreview);
    const hit = raycaster.intersectObjects(meshes, false)[0];
    selectPart(press.assetId, hit?.object instanceof THREE.Mesh ? preview.meshParts.get(hit.object) ?? null : null);
  }

  function fitView() {
    if (cameraRef.current && controlsRef.current && frameRef.current) {
      fitCameraToFrame(cameraRef.current, controlsRef.current, frameRef.current);
      invalidate.current?.();
    }
  }

  function moveCamera(event: KeyboardEvent<HTMLDivElement>) {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    // Leave browser shortcuts such as Ctrl+Plus and Alt+Left alone.
    if (event.ctrlKey || event.metaKey || event.altKey || !camera || !controls) return;
    const step = viewStepForKey(event.key, event.shiftKey);
    if (!step) return;
    event.preventDefault();
    if (step.kind === 'fit') return fitView();
    const offset = camera.position.clone().sub(controls.target);
    if (step.kind === 'pan') {
      const distance = offset.length();
      const shift = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0).multiplyScalar(step.right * distance)
        .addScaledVector(new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1), step.up * distance);
      camera.position.add(shift);
      controls.target.add(shift);
    } else {
      const orbit = new THREE.Spherical().setFromVector3(offset);
      if (step.kind === 'orbit') {
        orbit.theta += step.azimuth;
        // Stop just short of the poles, where the camera would flip over.
        orbit.phi = THREE.MathUtils.clamp(orbit.phi + step.polar, 0.01, Math.PI - 0.01);
      } else {
        orbit.radius = THREE.MathUtils.clamp(orbit.radius * step.scale, controls.minDistance, controls.maxDistance);
      }
      camera.position.copy(controls.target).add(offset.setFromSpherical(orbit));
    }
    controls.update();
    invalidate.current?.();
  }

  return (
    <div className={viewportLayout}>
      <div className={cn('absolute inset-0 outline-none [&>canvas]:block [&>canvas]:size-full data-[picking=true]:cursor-crosshair active:cursor-grabbing',
        // The canvas covers this element, so draw the focus ring above it.
        "after:pointer-events-none after:absolute after:inset-0 after:content-[''] focus-visible:after:ring-2 focus-visible:after:ring-ring focus-visible:after:ring-inset")}
        ref={hostRef} role={modelReady ? 'application' : undefined} aria-label="Interactive 3D model preview" data-picking={partsMode}
        tabIndex={modelReady ? 0 : undefined} aria-describedby={modelReady ? keyboardHelpId : undefined} onKeyDown={moveCamera}
        onPointerDown={beginPartPress} onPointerMove={trackPartPress} onPointerUpCapture={finishPartPress}
        onPointerCancel={() => { partPress.current = null; }}
        onLostPointerCapture={event => { if (partPress.current?.pointerId === event.pointerId) partPress.current = null; }} />
      {modelReady && (
        <div className="absolute bottom-2 left-2 flex max-w-[calc(100%-1rem)] flex-wrap items-center gap-1 rounded-lg border bg-popover p-1 sm:bottom-4 sm:left-4" role="group" aria-label="Viewport controls">
          <ToggleGroup type="single" orientation="horizontal" size="sm" spacing={1} value={visibleDisplay} aria-label="Display mode"
            onValueChange={value => {
              if (value === 'material' || value === 'solid' || value === 'wireframe' || value === 'parts') setDisplay(value);
            }}>
            <ToggleGroupItem value="material" aria-label="Material view">Material</ToggleGroupItem>
            <ToggleGroupItem value="solid" aria-label="Solid view">Solid</ToggleGroupItem>
            <ToggleGroupItem value="wireframe" aria-label="Triangle wireframe">Wireframe</ToggleGroupItem>
            {visibleParts && <ToggleGroupItem value="parts" aria-label="Part highlighting">Parts</ToggleGroupItem>}
          </ToggleGroup>
          <Button type="button" variant="ghost" size="icon-sm" aria-label="Fit view" title="Fit view" onClick={fitView}><CornersOutIcon aria-hidden="true" /></Button>
          {partsMode && visibleParts && <>
            <NativeSelect aria-label="Highlight part" size="sm" value={focusedPart ?? 'all'}
              onChange={event => selectPart(visibleParts.assetId, event.target.value === 'all' ? null : Number(event.target.value))}>
              <NativeSelectOption value="all">All parts</NativeSelectOption>
              {Array.from({ length: visibleParts.count }, (_, index) =>
                <NativeSelectOption key={index} value={index}>
                  {visibleParts.grouped && index === visibleParts.count - 1 ? 'Grouped fragments' : `Part ${index + 1}`}
                </NativeSelectOption>)}
            </NativeSelect>
            <Toggle variant="outline" size="sm" aria-label="Isolate selected part" disabled={focusedPart === null}
              pressed={isolatedPart !== null} onPressedChange={isolated =>
                setPartSelection(previous => previous?.assetId === visibleParts.assetId ? { ...previous, isolated } : previous)}>
              Isolate
            </Toggle>
          </>}
        </div>
      )}
      {rendererUnavailable && asset && (
        <Empty className="absolute inset-0" role="status">
          <EmptyHeader>
            <EmptyTitle>3D preview unavailable</EmptyTitle>
            <EmptyDescription>WebGL could not start in this browser. Local optimize and export are still available.</EmptyDescription>
          </EmptyHeader>
        </Empty>
      )}
      {loading && <PreviewLoading>Loading preview…</PreviewLoading>}
      {asset && failedId === asset.id && !rendererUnavailable && <PreviewFailed onRetry={() => setAttempt(count => count + 1)} />}
      {modelReady && <p id={keyboardHelpId} className="sr-only">
        Arrow keys orbit, Shift with arrow keys pans, plus and minus zoom, and Home fits the model to the view.
      </p>}
      {modelReady && <p className="pointer-events-none absolute right-4 bottom-4 hidden text-xs text-muted-foreground lg:block">
        {partsMode ? 'Click a part · Drag or arrow keys to orbit' : 'Drag or arrow keys to orbit · Scroll or +/− to zoom'}
      </p>}
    </div>
  );
}

function comparisonForAsset(asset: Asset, comparison: PreviewComparison | null | undefined): PreviewComparison | null {
  if (!comparison
    || !comparison.groupId.trim()
    || asset.kind !== 'mesh'
    || comparison.sourceAsset.kind !== 'mesh'
    || comparison.sourceAsset.id === comparison.resultAssetId
    || (comparison.side !== 'source' && comparison.side !== 'result')) {
    return null;
  }
  if (comparison.side === 'result' && asset.source_asset_id !== comparison.sourceAsset.id) return null;
  const expectedAssetId = comparison.side === 'source'
    ? comparison.sourceAsset.id
    : comparison.resultAssetId;
  return asset.id === expectedAssetId ? comparison : null;
}

function canonicalSourceFrameKey(asset: Asset): string {
  return `${asset.id}:${asset.sha256}`;
}

function cacheCanonicalSourceFrame(key: string, frame: PreviewFrame) {
  canonicalSourceFrameCache.delete(key);
  canonicalSourceFrameCache.set(key, {
    origin: [...frame.origin],
    target: [...frame.target],
    size: [...frame.size],
    maxDimension: frame.maxDimension,
  });
  if (canonicalSourceFrameCache.size > MAX_CANONICAL_SOURCE_FRAMES) {
    const oldestKey = canonicalSourceFrameCache.keys().next().value;
    if (oldestKey !== undefined) canonicalSourceFrameCache.delete(oldestKey);
  }
}

function fitCameraToFrame(camera: THREE.PerspectiveCamera, controls: OrbitControls, frame: PreviewFrame) {
  const target = new THREE.Vector3(...frame.target);
  const distance = frame.maxDimension * 1.65 / Math.min(camera.aspect, 1);
  camera.position.set(target.x + distance, target.y + distance * 0.72, target.z + distance * 1.15);
  camera.near = frame.maxDimension / 1000;
  camera.far = frame.maxDimension * 100;
  camera.updateProjectionMatrix();
  controls.target.copy(target);
  controls.minDistance = frame.maxDimension * 0.2;
  controls.maxDistance = frame.maxDimension * 12;
  controls.update();
}

