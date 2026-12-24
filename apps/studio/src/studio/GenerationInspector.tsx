import type { ComponentProps } from 'react';
import { Button } from '@/components/ui/button';
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyTitle } from '@/components/ui/empty';
import { Field, FieldLabel } from '@/components/ui/field';
import { NativeSelect, NativeSelectOptGroup, NativeSelectOption } from '@/components/ui/native-select';
import { Textarea } from '@/components/ui/textarea';
import { CloudNotice } from './CloudNotice';
import { PosedReferences, SingleReference } from './GenerationReferences';
import { GenerationParameterFields } from './GenerationSettings';
import { HelpTip } from './HelpTip';
import type { SettingsSection } from './SettingsPage';
import type { GenerationInputMode, GenerationViewMode, PosedViewMode } from './types';
import type { BackgroundRemoval } from './useBackgroundRemoval';
import { MAX_PROMPT_BYTES, type GenerationForm } from './useGenerationForm';
import { MAX_VARIANTS } from './variants';

export type AssetImportPurpose = 'library' | 'reference' | { mode: PosedViewMode; maxViews: number; index?: number };

const viewLabels: Record<GenerationViewMode, string> = { single: '1 view', four: '4 views', six: '6 views', custom: 'Custom views' };
const inputModeLabels: Record<GenerationInputMode, string> = { image: 'Image', text: 'Text' };
const generationModelGroups = [
  { provider: undefined, label: 'Local' },
  { provider: 'tripo', label: 'Tripo (cloud)' },
  { provider: 'meshy', label: 'Meshy (cloud)' },
] as const;

export function GenerationInspector({ form, load, removal, disabled, unavailable, cloudAvailable, onImport, onDropImage, openSettings }: {
  form: GenerationForm;
  load: ComponentProps<typeof SingleReference>['load'];
  removal: BackgroundRemoval;
  disabled: boolean;
  /** The engine answered, but no operation can run the chosen model. */
  unavailable: boolean;
  /** The engine offers cloud models, whether or not a provider is connected. */
  cloudAvailable: boolean;
  onImport: (files: File[], purpose: AssetImportPurpose) => void;
  onDropImage: (id: string, index?: number) => void;
  openSettings: (section: SettingsSection, backendId?: string) => void;
}) {
  const { profiles, hasCloud, profile, cloudModel, inputMode, viewMode } = form;
  const multiviewReady = profile?.installedPackages.includes('multiview') === true;
  const singleReference = <SingleReference image={form.source} load={load} removal={removal} disabled={disabled}
    onPick={files => onImport(files, 'reference')} onDropImage={onDropImage} onClear={() => form.setSource(null)} />;

  return (
    <section className="grid gap-4 p-4 text-xs/relaxed" id="model-generation">
      {profiles.length > 0 &&
        <Field>
          <FieldLabel htmlFor="generation-model">Generation model</FieldLabel>
          <NativeSelect className="w-full" id="generation-model" value={profile?.modelId ?? ''}
            onChange={event => form.chooseModel(event.target.value)} disabled={disabled}>
            {!profile && <NativeSelectOption value="" disabled>Select a model</NativeSelectOption>}
            {generationModelGroups.map(group => {
              const members = profiles.filter(candidate => candidate.cloud?.provider === group.provider);
              return members.length > 0 && <NativeSelectOptGroup key={group.label} label={group.label}>
                {members.map(member => <NativeSelectOption key={member.modelId} value={member.modelId}>
                  {member.label}{!member.ready ? ' (setup required)' : ''}
                </NativeSelectOption>)}
              </NativeSelectOptGroup>;
            })}
          </NativeSelect>
        </Field>
      }
      {profile && <>
        {cloudModel && <CloudNotice model={cloudModel} inputMode={inputMode} parameters={form.parameters} />}
        {profile.output === 'geometry_glb' && <p className="text-muted-foreground">Output: geometry-only GLB (no textures).</p>}
        {!profile.ready && <div className="grid gap-2">
          <p role="status" className="text-muted-foreground">{profile.setupMessage ?? 'The local runtime needs setup.'}</p>
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => openSettings('models')}>View model setup</Button>
            {!hasCloud && cloudAvailable && <Button variant="outline" size="sm" onClick={() => openSettings('connections')}>Connect cloud provider</Button>}
          </div>
        </div>}
        {profile.input_modes.length > 1 && <Field>
          <FieldLabel htmlFor="generation-input-mode">Input type</FieldLabel>
          <NativeSelect className="w-full" id="generation-input-mode" value={inputMode} disabled={disabled}
            onChange={event => {
              const next = profile.input_modes.find(mode => mode === event.target.value);
              if (next) form.setInputMode(next);
            }}>
            {profile.input_modes.map(mode => <NativeSelectOption key={mode} value={mode}>{inputModeLabels[mode]}</NativeSelectOption>)}
          </NativeSelect>
        </Field>}
        {inputMode === 'image' && profile.view_modes.length > 1 && <Field>
          <FieldLabel htmlFor="generation-view-mode">View mode</FieldLabel>
          <NativeSelect className="w-full" id="generation-view-mode" value={viewMode} disabled={disabled}
            onChange={event => {
              const next = profile.view_modes.find(mode => mode === event.target.value);
              if (next) form.setViewMode(next);
            }}>
            {profile.view_modes.map(mode => <NativeSelectOption key={mode} value={mode}
              disabled={mode !== 'single' && !multiviewReady}>{viewLabels[mode]}</NativeSelectOption>)}
          </NativeSelect>
          {!multiviewReady && profile.optionalPackages.includes('multiview')
            && <Button variant="outline" size="sm" className="self-start" onClick={() => openSettings('models', profile.id)}>Set up multiview</Button>}
        </Field>}
        {inputMode === 'text' ? <Field>
          <FieldLabel htmlFor="generation-prompt">Text prompt</FieldLabel>
          <Textarea id="generation-prompt" value={form.prompt} disabled={disabled}
            aria-invalid={form.invalidPrompt} onChange={event => form.setPrompt(event.currentTarget.value)} />
          {form.invalidPrompt && <p role="alert">Use at most {cloudModel ? `${cloudModel.prompt_max_chars} characters` : `${MAX_PROMPT_BYTES} UTF-8 bytes`} and no NUL characters.</p>}
        </Field> : viewMode === 'single'
          ? singleReference
          : <PosedReferences mode={viewMode} views={form.views} maxViews={profile.max_views} load={load} removal={removal} disabled={disabled}
            onPick={(files, index) => onImport(files, { mode: viewMode, maxViews: profile.max_views, index })}
            onDropImage={onDropImage}
            onChange={views => form.setViews(viewMode, () => views)} />}
        {!cloudModel && profile.ready && <Field>
          <div className="flex items-center gap-1"><FieldLabel htmlFor="generation-variants">Number of models</FieldLabel>
            <HelpTip label="About several models">Generates one model after another with different seeds. Compare them above the preview and keep the best one.</HelpTip></div>
          <NativeSelect className="w-full" id="generation-variants" value={form.count} disabled={disabled}
            onChange={event => form.setCount(Number(event.target.value))}>
            {Array.from({ length: MAX_VARIANTS }, (_, index) => <NativeSelectOption key={index} value={index + 1}>{index + 1}</NativeSelectOption>)}
          </NativeSelect>
        </Field>}
        {form.missingPackage && <div className="grid gap-2">
          <p role="status" className="text-muted-foreground">Automatic camera needs the camera estimation model.</p>
          <Button variant="outline" size="sm" className="justify-self-start" onClick={() => openSettings('models', profile.id)}>Set up camera estimation</Button>
        </div>}
        {form.fields.length > 0 && <section className="grid gap-3" aria-label="Model settings">
          <h3 className="font-medium">Model settings</h3>
          <GenerationParameterFields key={form.parametersKey} parameters={form.fields} cloud={!!cloudModel}
            mlx={profile.id === 'pixal3d-mlx'} draft={form.parameterDraft} disabled={disabled}
            onChange={form.changeParameters} />
        </section>}
      </>}
      {unavailable && (!profile ? !hasCloud : profile.ready) && <Empty className="border">
        <EmptyHeader>
          <EmptyTitle>No generation model is ready.</EmptyTitle>
          <EmptyDescription>You can still open and edit existing GLBs.</EmptyDescription>
        </EmptyHeader>
        <EmptyContent className="flex flex-wrap gap-2">
          <Button variant="secondary" onClick={() => openSettings('models')}>Open model setup</Button>
          {cloudAvailable && <Button variant="outline" onClick={() => openSettings('connections')}>Connect cloud provider</Button>}
        </EmptyContent>
      </Empty>}
      {!profile && singleReference}
    </section>
  );
}
