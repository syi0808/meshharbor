import { estimateCloudCost, pricingDate, pricingLinks } from './cloud-pricing';
import type { CloudModel, GenerationInputMode, GenerationParameters } from './types';

export function CloudNotice({ model, inputMode, parameters }: {
  model: CloudModel;
  inputMode: GenerationInputMode;
  parameters: GenerationParameters | null;
}) {
  const cost = parameters && estimateCloudCost(model.backend_id, inputMode, parameters.tuning);
  const provider = model.provider === 'tripo' ? 'Tripo' : 'Meshy';
  return <div className="grid gap-1 text-muted-foreground">
    <p>{model.input_modes?.length === 1 && inputMode === 'image' && 'Image input only. '}
      Sends {inputMode === 'text' ? 'your prompt' : 'your reference image'} to {provider} and uses that account’s credits.</p>
    <p aria-live="polite"><strong className="font-medium text-foreground">{cost ? `Estimated cost: ${cost}` : 'Estimate unavailable'}</strong>
      {' · '}<a className="underline" href={pricingLinks[model.provider]} target="_blank" rel="noreferrer">{provider} pricing</a></p>
    <p>List prices as of {pricingDate}. Actual charges may differ.</p>
  </div>;
}
