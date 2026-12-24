import { Button } from '@/components/ui/button';
import { Spinner } from '@/components/ui/spinner';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { isActiveJob } from './api';
import { jobStateLabel } from './job-activity';
import type { Job } from './types';

/** The models made from one input with different seeds: look at each, and keep one. */
export function VariantPicker({ variants, shown, disabled, onShow, onKeep }: {
  variants: Job[];
  /** The job whose model or progress is on screen. */
  shown: Job | undefined;
  disabled: boolean;
  onShow: (job: Job) => void;
  onKeep: (assetId: string) => void;
}) {
  const shownAsset = shown?.result?.asset_id;
  return <div role="group" aria-label="Variants" className="flex shrink-0 flex-wrap items-center gap-2 border-b bg-card px-3 py-2 text-xs text-card-foreground">
    <span className="text-muted-foreground">Seed</span>
    <ToggleGroup type="single" size="sm" variant="outline" className="flex-wrap" value={shown?.id ?? ''}
      onValueChange={id => {
        const next = variants.find(job => job.id === id);
        if (next && next.id !== shown?.id) onShow(next);
      }}>
      {variants.map(job => {
        const seed = job.parameters?.seed ?? 0;
        return <ToggleGroupItem key={job.id} value={job.id} disabled={disabled} className="tabular-nums"
          aria-label={`Seed ${seed}: ${jobStateLabel(job.state)}`} title={jobStateLabel(job.state)}>
          {isActiveJob(job) && <Spinner aria-hidden="true" />}{seed}{job.state === 'failed' && ' (failed)'}
        </ToggleGroupItem>;
      })}
    </ToggleGroup>
    {shownAsset && <Button variant="secondary" size="sm" className="ml-auto" disabled={disabled}
      title="Stops the others and moves their models to Trash" onClick={() => onKeep(shownAsset)}>Keep only this one</Button>}
  </div>;
}
