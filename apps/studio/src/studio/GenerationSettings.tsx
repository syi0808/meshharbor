import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from '@/components/ui/accordion';
import { Badge } from '@/components/ui/badge';
import { Checkbox } from '@/components/ui/checkbox';
import { Field, FieldError, FieldGroup, FieldLabel, FieldLegend, FieldSet } from '@/components/ui/field';
import { Input } from '@/components/ui/input';
import { NativeSelect, NativeSelectOption } from '@/components/ui/native-select';
import { Textarea } from '@/components/ui/textarea';
import { HelpTip } from './HelpTip';
import { preferredModelBackend } from './model-backends';
import type { GenerationInputMode, GenerationModel, GenerationParameter, GenerationParameters, GenerationTuning, RuntimeInfo } from './types';

type Draft = Record<string, string>;

export function selectableGenerationProfiles(runtime: RuntimeInfo | null): GenerationModel[] {
  if (!runtime) return [];
  const local: GenerationModel[] = (runtime.model_catalog ?? []).flatMap(model => {
    if (model.category === 'repart') return [];
    const backends = (runtime.model_backends ?? []).filter(backend =>
      model.backend_ids.includes(backend.id) && (backend.ready || model.id === 'lato2') && backend.generation?.id === backend.id);
    const selected = preferredModelBackend(backends, runtime.platform, backend => backend.ready === true);
    const profile = selected?.generation;
    if (!profile) return [];
    const modes = profile.input_modes === undefined ? (['image'] as const) : profile.input_modes;
    if (!modes.length) return [];
    return [{
      ...profile,
      modelId: model.id,
      label: model.title,
      ready: selected.ready === true,
      setupMessage: selected.ready ? undefined : selected.missing?.[0] ?? 'Install a supported LATO.2 backend under Settings → Models.',
      output: model.output,
      input_modes: [...modes],
      view_modes: profile.view_modes ?? ['single'],
      max_views: profile.max_views ?? 1,
      multiviewReady: selected.multiview_ready === true,
      multiviewInstallable: selected.optional_packages?.includes('multiview') === true,
    }];
  });
  const cloud: GenerationModel[] = (runtime.cloud_models ?? []).filter(model => model.connected).map(model => ({
    id: model.backend_id,
    modelId: model.backend_id,
    label: model.title,
    cloud: model,
    ready: true,
    parameters: [],
    input_modes: model.input_modes ?? ['image', 'text'],
    view_modes: ['single'],
    max_views: 1,
    multiviewReady: false,
    multiviewInstallable: false,
  }));
  return [...local, ...cloud];
}

function parameterValue(parameter: GenerationParameter, draft: Draft): string {
  const fallback = String(parameter.default ?? '');
  if (parameter.kind === 'fixed') return fallback;
  const value = draft[parameter.id] ?? fallback;
  if (parameter.kind === 'choice' && parameter.variants?.length
      && !parameter.values?.some(choice => String(choice) === value)) return fallback;
  return value;
}

function parseParameter(parameter: GenerationParameter, input: string): number | string | boolean | null | undefined {
  // Undefined is an omitted optional field; null is invalid input.
  if (parameter.default === null && input.trim() === '') return undefined;
  if (parameter.kind === 'choice') return parameter.values?.find(value => String(value) === input) ?? null;
  if (parameter.kind === 'boolean') return input === 'true' ? true : input === 'false' ? false : null;
  if (parameter.kind === 'text') {
    return !input.includes('\0') && Array.from(input).length <= (parameter.max_chars ?? 0) ? input : null;
  }
  if (input.trim() === '') return null;
  const value = Number(input);
  if (parameter.kind === 'fixed') return value === parameter.default ? value : null;
  if (parameter.kind === 'integer' && !Number.isSafeInteger(value)) return null;
  if (parameter.id === 'max_faces' && value > 0 && value < 4) return null;
  return Number.isFinite(value) && value >= (parameter.min ?? Number.MIN_SAFE_INTEGER)
    && value <= (parameter.max ?? Number.MAX_SAFE_INTEGER) ? value : null;
}

export function visibleGenerationParameters(profile: GenerationModel, mode: GenerationInputMode, draft: Draft, posed: boolean) {
  if (!profile.cloud) return profile.parameters.filter(parameter => !posed || !parameter.single_view_only);
  const values: GenerationTuning = {};
  const applies = (conditions: GenerationParameter['requires']) =>
    Object.entries(conditions ?? {}).every(([id, allowed]) => allowed.includes(values[id] ?? null));
  const result: GenerationParameter[] = [];
  for (const parameter of profile.cloud.parameters?.[mode] ?? []) {
    if (!applies(parameter.requires)) continue;
    let field = parameter;
    for (const { when, ...changes } of parameter.variants ?? []) {
      if (applies(when)) field = { ...field, ...changes };
    }
    const value = parseParameter(field, parameterValue(field, draft));
    if (value !== undefined && value !== null) values[field.id] = value;
    result.push(field);
  }
  return result;
}

function hasInvalidInterval(parameter: GenerationParameter, value: string, parameters: GenerationParameter[], draft: Draft): boolean {
  if (!parameter.id.endsWith('guidance_start')) return false;
  const end = parameters.find(candidate => candidate.id === parameter.id.replace(/guidance_start$/, 'guidance_end'));
  return end !== undefined && Number(value) > Number(parameterValue(end, draft));
}

export function generationParameters(parameters: GenerationParameter[], draft: Draft, cloud: boolean): GenerationParameters | null {
  const tuning: GenerationTuning = {};
  const core: Record<string, number> = {};
  for (const parameter of parameters) {
    const raw = parameterValue(parameter, draft);
    const value = parseParameter(parameter, raw);
    if (value === null) return null;
    if (value === undefined) continue;
    if (cloud) {
      if (draft[parameter.id] === raw) tuning[parameter.id] = value;
    } else if (parameter.tuning) tuning[parameter.id] = value;
    else if (typeof value === 'number') core[parameter.id] = value;
  }
  for (const stage of ['structure', 'shape', 'texture']) {
    const start = tuning[`${stage}_guidance_start`];
    const end = tuning[`${stage}_guidance_end`];
    if (typeof start === 'number' && typeof end === 'number' && start > end) return null;
  }
  return { ...core, ...(Object.keys(tuning).length ? { tuning } : {}) };
}

export function GenerationParameterFields({ parameters, draft, cloud, disabled, onChange }: {
  parameters: GenerationParameter[];
  draft: Draft;
  cloud: boolean;
  disabled: boolean;
  onChange: (id: string, value: string) => void;
}) {
  const sections = new Map<string, GenerationParameter[]>();
  for (const parameter of parameters) {
    const group = parameter.section ?? 'Output';
    sections.set(group, [...(sections.get(group) ?? []), parameter]);
  }
  return <Accordion type="multiple" defaultValue={cloud ? ['Output', 'Geometry'] : ['Output', 'Sampling']} className="min-w-0">
    {[...sections].map(([section, fields]) => <AccordionItem key={section} value={section}>
      <AccordionTrigger className="items-center gap-2 focus-visible:border-ring">
        <span>{section}</span>
        {fields.some(parameter => {
          const value = parameterValue(parameter, draft);
          return parseParameter(parameter, value) === null || hasInvalidInterval(parameter, value, parameters, draft);
        }) && <Badge variant="destructive">Check values</Badge>}
      </AccordionTrigger>
      <AccordionContent className="px-1">
      <FieldSet className="min-w-0">
      <FieldLegend variant="label" className="sr-only">{section}</FieldLegend>
      <FieldGroup className="gap-3">
        {fields.map(parameter => {
          const id = `generation-parameter-${parameter.id}`;
          const value = parameterValue(parameter, draft);
          const invalid = parseParameter(parameter, value) === null;
          const invalidInterval = hasInvalidInterval(parameter, value, parameters, draft);
          const describedBy = invalid || invalidInterval ? `${id}-error` : undefined;
          const label = <>
            <FieldLabel htmlFor={id}>{parameter.label}</FieldLabel>
            {parameter.description && <HelpTip label={`About ${parameter.label}`}>{parameter.description}</HelpTip>}
          </>;
          return <Field key={parameter.id} data-invalid={invalid || invalidInterval || undefined}>
            {parameter.kind === 'boolean' ? <div className="flex items-center gap-2">
              <Checkbox id={id} checked={value === 'true'} disabled={disabled} aria-describedby={describedBy}
                onCheckedChange={checked => onChange(parameter.id, String(checked === true))} />
              {label}
            </div> : <>
              <div className="flex items-center gap-1">{label}</div>
              {parameter.kind === 'choice' ? <NativeSelect id={id} className="w-full" value={value}
                disabled={disabled || parameter.default !== null && parameter.values?.length === 1}
                aria-invalid={invalid} aria-describedby={describedBy} onChange={event => onChange(parameter.id, event.target.value)}>
                {parameter.default === null && <NativeSelectOption value="">Provider default</NativeSelectOption>}
                {parameter.values?.map(option => <NativeSelectOption key={option} value={option}>
                  {parameter.id === 'output_format' ? (option === 'gltf' ? 'glTF' : String(option).toUpperCase()) : option}
                </NativeSelectOption>)}
              </NativeSelect> : parameter.kind === 'text' ? <Textarea id={id} value={value} disabled={disabled}
                aria-invalid={invalid} aria-describedby={describedBy} onChange={event => onChange(parameter.id, event.target.value)} />
                : <Input id={id} type="number" value={value} disabled={disabled}
                readOnly={parameter.kind === 'fixed'} min={parameter.kind === 'fixed' ? undefined : parameter.min}
                max={parameter.kind === 'fixed' ? undefined : parameter.max}
                placeholder={parameter.default === null ? 'Provider default' : undefined}
                step={parameter.kind === 'number' ? 'any' : 1}
                aria-invalid={invalid || invalidInterval} aria-describedby={describedBy} onChange={event => onChange(parameter.id, event.target.value)} />}
            </>}
            {(invalid || invalidInterval) && <FieldError id={`${id}-error`}>{invalidInterval ? 'Start must not exceed end.'
              : parameter.kind === 'text' ? `Use at most ${parameter.max_chars} characters and no NUL characters.`
                : parameter.kind === 'integer' || parameter.kind === 'number'
                  ? `Enter ${parameter.kind === 'integer' ? 'a whole number' : 'a number'}${parameter.min !== undefined && parameter.max !== undefined
                    ? ` from ${parameter.min.toLocaleString()} to ${parameter.max.toLocaleString()}` : ''}.`
                  : 'Choose a supported value.'}</FieldError>}
          </Field>;
        })}
      </FieldGroup>
      </FieldSet>
      </AccordionContent>
    </AccordionItem>)}
  </Accordion>;
}
