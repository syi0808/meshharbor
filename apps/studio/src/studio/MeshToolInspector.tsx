import { SlidersHorizontalIcon } from '@phosphor-icons/react';
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from '@/components/ui/accordion';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import { Field, FieldDescription, FieldLabel } from '@/components/ui/field';
import { Input } from '@/components/ui/input';
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select';
import { Slider } from '@/components/ui/slider';
import { Spinner } from '@/components/ui/spinner';
import { ActionButton } from './ActionButton';
import { Disclosure } from './Disclosure';
import { HelpTip } from './HelpTip';
import { DEFAULT_VOXEL_RESOLUTION, MAX_VOXEL_RESOLUTION, type meshCapabilities, meshOperationOptions, MIN_VOXEL_RESOLUTION, toolAcceptsMesh } from './mesh-tools';
import { MeshToMeshSettings, selectableMeshToMeshModels } from './MeshToMeshSettings';
import { RepartSettings } from './RepartSettings';
import type { SettingsSection } from './SettingsPage';
import type { Asset, MeshOperationId, MeshParameters, Operation, RuntimeInfo } from './types';
import type { MeshToolForm } from './useMeshToolForm';

export function MeshToolInspector({
  tool: toolId, form, asset, mesh, runtime, operations, connected, busy, runningOperation, canSimplify, installingBackend,
  onChooseModel, onSimplify, onRun, onRenderViews, onInstallBackend, openSettings,
}: {
  tool: 'optimize' | MeshOperationId;
  form: MeshToolForm;
  asset: Asset | null;
  mesh: ReturnType<typeof meshCapabilities>;
  runtime: RuntimeInfo | null;
  operations: Operation[];
  connected: boolean;
  busy: boolean;
  /** The operation of the job that is running, if any. */
  runningOperation: string | null;
  canSimplify: boolean;
  installingBackend: boolean;
  onChooseModel: () => void;
  onSimplify: () => void;
  onRun: (operation: MeshOperationId, parameters: MeshParameters) => void;
  onRenderViews: () => void;
  onInstallBackend: () => void;
  openSettings: (section: SettingsSection) => void;
}) {
  const tool = meshOperationOptions.find(option => option.id === toolId);
  const backend = runtime?.quadriflow_backend;
  const implemented = (id: MeshOperationId) => operations.some(operation => operation.id === id && operation.implemented);
  const available = tool !== undefined && implemented(tool.id);
  const running = runningOperation !== null;
  const idle = connected && !busy && !running;
  const editable = toolAcceptsMesh(toolId, mesh);
  const locked = !editable || busy || running;
  const canPrepare = mesh.editable && idle && !form.checkingInput;

  return <>
    <div className="grid min-w-0 gap-1 border-b px-4 py-3 text-xs">
      <span className="text-muted-foreground">Selected model</span>
      {asset && mesh.isMesh ? <span className="truncate font-medium" title={asset.name}>{asset.name}</span>
        : <Button variant="outline" size="sm" className="justify-self-start" onClick={onChooseModel}>Choose a 3D model</Button>}
      {!editable && mesh.animated && <p className="text-muted-foreground" role="status">
        This GLB is animated. Import a static GLB to edit this model.
      </p>}
      {!editable && mesh.deformable && <p className="text-muted-foreground" role="status">
        This GLB has skins or morph targets. Import a static GLB to edit this model.
      </p>}
      {mesh.compressed && <p className="text-muted-foreground" role="status">
        This GLB is compressed. Select an earlier uncompressed version in Version history or import an uncompressed GLB to edit it.
      </p>}
    </div>
    {toolId === 'optimize' && <div className="grid gap-4 p-4 text-xs/relaxed">
      <Field>
        <div className="flex items-center gap-1">
          <FieldLabel htmlFor="triangle-target">Triangle limit</FieldLabel>
          <HelpTip label="About the triangle limit">Set a limit below the source triangle count. If the result cannot meet that limit, no result is saved.</HelpTip>
        </div>
        <Input id="triangle-target" type="number" min="1" max={Math.max(1, form.triangleInputMax)} step="1" value={form.targetTriangles}
          aria-invalid={mesh.editable && !form.validTriangleLimit} aria-describedby={mesh.editable && !form.validTriangleLimit ? 'triangle-limit-description' : undefined}
          onChange={(event) => form.setTargetTriangles(Number(event.target.value))} disabled={!mesh.editable || form.triangleInputMax < 1 || running || busy} />
        {mesh.editable && !form.validTriangleLimit && <FieldDescription id="triangle-limit-description">
          {form.triangleInputMax < 1 ? 'This mesh already has one triangle.'
            : form.triangleInputMax === 1 ? 'Enter 1 as the triangle limit.'
            : `Enter a whole number from 1 to ${form.triangleInputMax.toLocaleString()}.`}
        </FieldDescription>}
      </Field>
      <div className="flex items-center gap-2 text-muted-foreground [&>span]:shrink-0">
        <span>Smaller</span>
        <Slider className="min-w-0 flex-1" aria-label="Triangle limit" min={1} max={form.triangleSliderMax} step={1}
          value={[Math.max(1, Math.min(form.targetTriangles, form.triangleSliderMax))]} onValueChange={([value]) => form.setTargetTriangles(value)}
          disabled={!mesh.editable || form.triangleInputMax <= 1 || running || busy} />
        <span>More detail</span>
      </div>
      <Accordion type="single" collapsible>
        <AccordionItem value="shape-protection">
          <AccordionTrigger>Shape protection</AccordionTrigger>
          <AccordionContent>
            <div className="grid gap-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1"><span>Error tolerance</span>
                  <HelpTip label="About error tolerance">Lower tolerance protects the shape but may prevent the mesh from reaching the triangle limit. The limit is never exceeded.</HelpTip>
                </div>
              </div>
              <Slider aria-label="Quick geometric error adjustment" min={0.001} max={0.08} step={0.001}
                value={[form.validMaxError ? Math.max(0.001, Math.min(0.08, form.maxError)) : 0.02]}
                onValueChange={([value]) => form.setMaxErrorDraft(String(value))} disabled={locked} />
              <Input aria-label="Maximum geometric error" aria-invalid={!form.validMaxError} type="number" min="0" max="1" step="any"
                value={form.maxErrorDraft} onChange={event => form.setMaxErrorDraft(event.currentTarget.value)} disabled={locked} />
              {!form.validMaxError && <FieldDescription>Enter an error tolerance from 0 to 1.</FieldDescription>}
            </div>
          </AccordionContent>
        </AccordionItem>
      </Accordion>
      <ActionButton className="w-full" disabled={!canSimplify || !idle} onClick={onSimplify}>
        <SlidersHorizontalIcon aria-hidden="true" /> Optimize mesh
      </ActionButton>
    </div>}

    {tool && <section className="grid gap-4 p-4 text-xs/relaxed" aria-label={tool.title}>
      <p className="text-muted-foreground">{tool.description}</p>
      {tool.id === 'mesh.retopology' && !available && backend && (
        <p className="text-muted-foreground">{backend.message}</p>
      )}
      {tool.id === 'mesh.retopology_lato2' ? runtime && <MeshToMeshSettings models={selectableMeshToMeshModels(runtime)} running={runningOperation === tool.id}
        disabled={!mesh.editable || !available || !idle}
        onRun={parameters => onRun('mesh.retopology_lato2', parameters)}
        onSetup={() => openSettings('models')} /> : tool.id === 'mesh.repart' ? operations.length > 0 && <RepartSettings form={form.repart}
        available={available} disabled={!editable || !idle} rendering={runningOperation === 'mesh.repart_views'}
        onRender={onRenderViews} onRun={parameters => onRun('mesh.repart', parameters)}
        onSetup={() => openSettings('models')} /> : <div className="grid gap-2">
        {form.parameters.map(field => 'choices' in field ? <Field key={field.name}>
          <FieldLabel htmlFor={`mesh-parameter-${field.name}`}>{field.label}</FieldLabel>
          <NativeSelect id={`mesh-parameter-${field.name}`} className="w-full" value={field.draft} disabled={locked}
            aria-describedby={`mesh-parameter-${field.name}-hint`}
            onChange={event => form.setParameter(field.name, event.currentTarget.value)}>
            {field.choices.map(choice => <NativeSelectOption key={choice.value} value={choice.value}>{choice.label}</NativeSelectOption>)}
          </NativeSelect>
          <FieldDescription id={`mesh-parameter-${field.name}-hint`} aria-live="polite">
            {field.choices.find(choice => choice.value === field.draft)?.description}
          </FieldDescription>
        </Field> : <Field key={field.name}>
          <FieldLabel htmlFor={`mesh-parameter-${field.name}`}>{field.label}</FieldLabel>
          <Input id={`mesh-parameter-${field.name}`} type="number" min={field.min} max={field.max} step={field.step}
            value={field.draft} aria-invalid={!field.valid} disabled={locked}
            onChange={event => form.setParameter(field.name, event.currentTarget.value)} />
          {!field.valid && <FieldDescription>Enter {field.step === '1' ? 'a whole number' : 'a number'} from {field.min} to {field.max}.</FieldDescription>}
          {field.valid && field.emptyHint && <FieldDescription>{field.emptyHint}</FieldDescription>}
        </Field>)}
        {tool.id === 'mesh.voxel_remesh' && <Field>
          <FieldLabel htmlFor="voxel-resolution">Voxel resolution</FieldLabel>
          <Input id="voxel-resolution" type="number" min={MIN_VOXEL_RESOLUTION} max={MAX_VOXEL_RESOLUTION} step="1"
            value={form.voxelResolutionDraft} aria-invalid={!form.validVoxelResolution} aria-describedby="voxel-resolution-hint"
            onChange={event => form.setVoxelResolutionDraft(event.currentTarget.value)} disabled={locked} />
          <FieldDescription id="voxel-resolution-hint">
            {MIN_VOXEL_RESOLUTION}–{MAX_VOXEL_RESOLUTION}. Higher values can preserve more detail but may leave gaps unresolved.
          </FieldDescription>
        </Field>}
        {tool.id === 'mesh.retopology' && <>
          <Field orientation="horizontal">
            <Checkbox id="use-quad-target" checked={form.quadTargetEnabled}
              onCheckedChange={checked => form.setQuadTargetEnabled(checked === true)} disabled={locked} />
            <FieldLabel htmlFor="use-quad-target">Set target quads</FieldLabel>
            <HelpTip label="About the quad target">Leave off to let QuadriFlow choose the mesh density. A custom target is approximate.</HelpTip>
          </Field>
          {form.quadTargetEnabled && <Field>
            <div className="flex items-center gap-1">
              <FieldLabel htmlFor="quad-target">Target quads</FieldLabel>
              <span id="quad-range" className="text-muted-foreground">4–50,000</span>
            </div>
            <Input id="quad-target" type="number" min="4" max="50000" step="1"
              value={form.targetQuads} aria-invalid={!form.validQuadTarget} aria-describedby="quad-range"
              onChange={event => form.setTargetQuads(event.currentTarget.value)} disabled={locked} />
          </Field>}
          {(form.checkingInput || form.inputCheck) && <div className="flex items-center gap-1 text-muted-foreground">
            <span role="status" className="flex items-center gap-1">
              {form.checkingInput ? <><Spinner aria-hidden="true" /> Checking input…</>
                : form.inputCheck?.appearance_projection_required ? 'Textured input passed' : 'Geometry-only input passed'}
            </span>
            {form.inputCheck && <HelpTip label="About the input check">
              {form.inputCheck.input_triangles.toLocaleString()} triangles. The solver did not run.
              {form.inputCheck.coincident_boundary_vertices_joined && ' Exact seams can be joined without changing the source.'}
            </HelpTip>}
          </div>}
          <ActionButton variant="outline" className="w-full"
            disabled={!canPrepare || !implemented('mesh.cleanup')}
            onClick={() => onRun('mesh.cleanup', { for_retopology: true })}
          >
            Run Cleanup first
          </ActionButton>
          <ActionButton variant="outline" className="w-full" aria-describedby="retopology-voxel-hint"
            disabled={!canPrepare || !implemented('mesh.voxel_remesh')}
            onClick={() => onRun('mesh.voxel_remesh', {})}
          >
            Run Voxel Remesh
          </ActionButton>
          <p id="retopology-voxel-hint" className="text-muted-foreground">
            Voxel Remesh rebuilds the surface as a geometry-only version at resolution {DEFAULT_VOXEL_RESOLUTION}.
          </p>
        </>}
        <ActionButton
          className="w-full"
          disabled={!editable || !available || !idle || !form.ready}
          onClick={() => onRun(tool.id, form.parametersFor(tool.id))}
        >
          Run {tool.title}
        </ActionButton>
      </div>}
    </section>}

    {toolId === 'mesh.retopology' && runtime && <Disclosure className="mx-4 mb-4 border-y py-2 text-xs/relaxed" title="Retopology availability">
      <div className="my-2 flex flex-wrap items-center justify-between gap-x-2">
        <span>QuadriFlow backend</span>
        <div className="flex items-center gap-1 text-muted-foreground">
          <span>{backend?.status.replaceAll('_', ' ') ?? 'Connect engine'}</span>
          <HelpTip label="About the QuadriFlow backend">
            {backend ? <>{backend.message} {backend.next_step}</>
              : 'Retopology needs an available QuadriFlow backend.'}
          </HelpTip>
        </div>
      </div>
      {!backend?.available && <Button onClick={onInstallBackend} disabled={!backend?.install_available || installingBackend || !connected}>
        {installingBackend ? 'Installing…' : backend?.install_available ? 'Install QuadriFlow' : 'Install unavailable'}
      </Button>}
    </Disclosure>}
  </>;
}
