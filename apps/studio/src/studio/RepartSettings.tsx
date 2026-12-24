import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Spinner } from '@/components/ui/spinner';
import { ActionButton } from './ActionButton';
import { PartPicker } from './PartPicker';
import { repartParameters } from './repart';
import type { MeshParameters } from './types';
import type { RepartForm } from './useRepart';

export function RepartSettings({ form, available, disabled, rendering, onRender, onRun, onSetup }: {
  form: RepartForm;
  /** Whether GeoSAM2 is installed. */
  available: boolean;
  disabled: boolean;
  rendering: boolean;
  onRender: () => void;
  onRun: (parameters: MeshParameters) => void;
  onSetup: () => void;
}) {
  const [open, setOpen] = useState(false);
  if (!available) return <div className="grid gap-3">
    <p role="status" className="text-muted-foreground">Install GeoSAM2 to separate a part.</p>
    <Button variant="outline" size="sm" onClick={onSetup}>View model setup</Button>
  </div>;

  const { views } = form;
  if (form.problem) return <p role="alert" className="wrap-anywhere">{form.problem}</p>;
  return <div className="grid gap-3">
    {form.checking && <p role="status" className="flex items-center gap-1 text-muted-foreground"><Spinner aria-hidden="true" /> Checking views…</p>}
    {views?.ready ? <>
      <p className="text-muted-foreground">Point at the part in one of {views.count} views of the model.</p>
      <ActionButton className="w-full" disabled={disabled} onClick={() => setOpen(true)}>Choose a part</ActionButton>
    </> : <>
      <p className="text-muted-foreground">
        First, Blender draws the model from 12 sides so that you can point at a part. This needs Blender 4.2 or later.
      </p>
      <ActionButton className="w-full" disabled={disabled || !views} onClick={onRender}>
        {rendering ? 'Rendering views…' : 'Render views'}
      </ActionButton>
    </>}
    {views?.ready && <Dialog open={open} onOpenChange={setOpen}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-auto sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>Choose a part</DialogTitle>
          <DialogDescription>
            Click on the part to separate. What will be separated is highlighted. If too much comes along, mark places to leave out. Points belong to one view; choosing another view clears them.
          </DialogDescription>
        </DialogHeader>
        <PartPicker views={views} selection={form.selection} loadView={form.loadView} loadPreview={form.loadPreview}
          onSelect={form.select} onMissing={form.refresh} disabled={disabled} onRun={() => {
            setOpen(false);
            onRun(repartParameters(form.selection));
          }} />
      </DialogContent>
    </Dialog>}
  </div>;
}
