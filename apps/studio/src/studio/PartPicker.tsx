import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { ArrowCounterClockwiseIcon, MinusIcon, PlusIcon } from '@phosphor-icons/react';
import { Button } from '@/components/ui/button';
import { DialogFooter } from '@/components/ui/dialog';
import { Skeleton } from '@/components/ui/skeleton';
import { Spinner } from '@/components/ui/spinner';
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group';
import { cn } from '@/lib/utils';
import { ActionButton } from './ActionButton';
import { MAX_REPART_CLICKS, moveCrosshair, pixelAt, selectionStatus, type PartSelection } from './repart';
import type { Click, RepartViews } from './types';
import { usePartPreview, type LoadPreview } from './usePartPreview';

type LoadView = (view: number, signal: AbortSignal) => Promise<Blob>;

function useViewPictures(count: number, load: LoadView) {
  const [pictures, setPictures] = useState<ReadonlyMap<number, string>>(new Map());
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    const urls: string[] = [];
    for (let view = 0; view < count; view += 1) {
      void load(view, controller.signal).then(blob => {
        if (controller.signal.aborted) return;
        const url = URL.createObjectURL(blob);
        urls.push(url);
        setPictures(current => new Map(current).set(view, url));
      }).catch(cause => {
        if (!controller.signal.aborted) setProblem(cause instanceof Error ? cause.message : 'Could not load the views.');
      });
    }
    return () => {
      controller.abort();
      for (const url of urls) URL.revokeObjectURL(url);
      setPictures(new Map());
      setProblem(null);
    };
  }, [count, load]);
  return { pictures, problem };
}

/** The views are transparent around the model. */
function showsModel(picture: HTMLImageElement, [x, y]: Click): boolean {
  const canvas = document.createElement('canvas');
  canvas.width = 1;
  canvas.height = 1;
  const context = canvas.getContext('2d');
  if (!context) return true;
  context.drawImage(picture, -x, -y);
  return context.getImageData(0, 0, 1, 1).data[3] > 0;
}

export function PartPicker({ views, selection, loadView, loadPreview, disabled, onSelect, onMissing, onRun }: {
  views: RepartViews;
  selection: PartSelection;
  loadView: LoadView;
  loadPreview: LoadPreview;
  disabled: boolean;
  onSelect: (selection: PartSelection) => void;
  /** Called to look again after a view could not be loaded. */
  onMissing: () => void;
  onRun: () => void;
}) {
  const { pictures, problem } = useViewPictures(views.count, loadView);
  const preview = usePartPreview(selection, loadPreview);
  const picture = useRef<HTMLImageElement>(null);
  const [include, setInclude] = useState(true);
  /** Shown while the picture is used with the keyboard. */
  const [crosshair, setCrosshair] = useState<Click | null>(null);
  const [hint, setHint] = useState('');
  const { view, clicks } = selection;
  const url = pictures.get(view);
  const center: Click = [views.size / 2, views.size / 2];

  function mark(event: MouseEvent) {
    if (!picture.current?.complete) return;
    // Enter and Space also click, but have no position.
    const keyboard = event.detail === 0;
    const at = keyboard ? crosshair ?? center : pixelAt(event, picture.current.getBoundingClientRect(), views);
    if (!keyboard) setCrosshair(null);
    if (clicks.length >= MAX_REPART_CLICKS) return setHint('Undo a point to add another.');
    if (!showsModel(picture.current, at)) return setHint('That point is beside the model. Click on the model.');
    setHint('');
    onSelect({ view, clicks: [...clicks, { at, include }] });
  }

  function steer(event: KeyboardEvent) {
    const next = moveCrosshair(crosshair ?? center, event.key, event.shiftKey, views);
    if (!next) return;
    event.preventDefault();
    setCrosshair(next);
  }

  if (problem) return <div className="grid justify-items-start gap-2">
    <p role="alert" className="wrap-anywhere">{problem}</p>
    <Button variant="outline" size="sm" onClick={onMissing}>Check the views again</Button>
  </div>;

  return <>
    <div className="grid min-w-0 gap-3 sm:grid-cols-[minmax(0,1fr)_12rem]">
      <button type="button" aria-label={`View ${view + 1} of ${views.count}. Add a point`} aria-describedby="part-picker-keys" disabled={!url}
        className="relative mx-auto block aspect-square w-full max-w-[max(12rem,calc(100dvh-17rem))] cursor-crosshair overflow-hidden rounded-md bg-muted outline-none focus-visible:ring-2 focus-visible:ring-ring"
        onClick={mark} onKeyDown={steer} onBlur={() => setCrosshair(null)}
        onFocus={event => { if (event.currentTarget.matches(':focus-visible')) setCrosshair(center); }}>
        {url ? <img key={url} ref={picture} src={url} alt="" draggable={false} className="size-full" /> : <Skeleton className="size-full" />}
        {url && preview.url && <span aria-hidden="true" data-preview style={{ maskImage: `url(${preview.url})`, maskSize: '100% 100%' }}
          className={cn('absolute inset-0 bg-emerald-500/60 transition-opacity', preview.updating && 'opacity-50')} />}
        <svg viewBox={`0 0 ${views.size} ${views.size}`} aria-hidden="true" className="pointer-events-none absolute inset-0 size-full">
          {clicks.map((click, index) => <g key={index} transform={`translate(${click.at[0]} ${click.at[1]})`} data-point={click.include ? 'include' : 'exclude'}
            className={click.include ? 'fill-emerald-600' : 'fill-red-600'}>
            <circle r="18" stroke="white" strokeWidth="5" />
            <path d={click.include ? 'M-8 0H8M0 -8V8' : 'M-8 0H8'} stroke="white" strokeWidth="5" />
          </g>)}
          {crosshair && <g transform={`translate(${crosshair[0]} ${crosshair[1]})`} fill="none" data-crosshair>
            <path d="M-44 0H-12M12 0H44M0 -44V-12M0 12V44" stroke="black" strokeWidth="12" />
            <path d="M-44 0H-12M12 0H44M0 -44V-12M0 12V44" stroke="white" strokeWidth="5" />
          </g>}
        </svg>
        {preview.updating && <span aria-hidden="true"
          className="animate-in fade-in fill-mode-backwards delay-300 absolute bottom-2 left-2 flex items-center gap-1 rounded-md bg-background px-2 py-1 text-xs text-foreground">
          <Spinner /> Updating…
        </span>}
      </button>
      <div className="grid min-w-0 content-start gap-3">
        <ToggleGroup type="single" aria-label="View" value={String(view)} spacing={1} className="grid w-full grid-cols-6 sm:grid-cols-3"
          onValueChange={value => {
            if (!value || Number(value) === view) return;
            setHint('');
            onSelect({ view: Number(value), clicks: [] });
          }}>
          {Array.from({ length: views.count }, (_, index) => {
            const thumbnail = pictures.get(index);
            return <ToggleGroupItem key={index} value={String(index)} aria-label={`View ${index + 1}`}
              className="aspect-square h-auto w-full min-w-0 border bg-muted p-0.5 data-[state=on]:border-primary data-[state=on]:ring-1 data-[state=on]:ring-primary">
              {thumbnail ? <img src={thumbnail} alt="" draggable={false} className="size-full" /> : <Skeleton className="size-full" />}
            </ToggleGroupItem>;
          })}
        </ToggleGroup>
        <ToggleGroup type="single" aria-label="New points" variant="outline" spacing={1} value={include ? 'include' : 'exclude'} className="flex-wrap"
          onValueChange={value => { if (value) setInclude(value === 'include'); }}>
          <ToggleGroupItem value="include"><PlusIcon aria-hidden="true" /> Part</ToggleGroupItem>
          <ToggleGroupItem value="exclude"><MinusIcon aria-hidden="true" /> Leave out</ToggleGroupItem>
        </ToggleGroup>
        <div className="flex flex-wrap items-center gap-1">
          <ActionButton variant="outline" size="sm" disabled={!clicks.length} onClick={() => { setHint(''); onSelect({ view, clicks: clicks.slice(0, -1) }); }}>
            <ArrowCounterClockwiseIcon aria-hidden="true" /> Undo
          </ActionButton>
          <ActionButton variant="outline" size="sm" disabled={!clicks.length} onClick={() => { setHint(''); onSelect({ view, clicks: [] }); }}>Clear</ActionButton>
        </div>
        <p role="status" className="text-muted-foreground">
          {hint || selectionStatus(selection, preview)}
        </p>
        <p id="part-picker-keys" className="text-muted-foreground">With the keyboard, move the crosshair with the arrow keys and press Enter. Shift moves in small steps.</p>
      </div>
    </div>
    <DialogFooter>
      <ActionButton disabled={disabled || !clicks.some(click => click.include)} onClick={onRun}>Separate part</ActionButton>
    </DialogFooter>
  </>;
}
