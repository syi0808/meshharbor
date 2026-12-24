import type { Click, RepartParameters, RepartViews } from './types';

export const MAX_REPART_CLICKS = 16;

/** The part selected for Repart. The clicks are pixels of the one view they were made in. */
export interface PartSelection {
  view: number;
  clicks: ReadonlyArray<{ at: Click; include: boolean }>;
}

export const NOTHING_SELECTED: PartSelection = { view: 0, clicks: [] };

export function repartParameters({ view, clicks }: PartSelection): RepartParameters {
  const marked = (include: boolean) => clicks.filter(click => click.include === include).map(click => click.at);
  return { view, include: marked(true), exclude: marked(false) };
}

/** One line that says how far the selection is, for the eye and for screen readers. */
export function selectionStatus(
  { clicks }: PartSelection,
  preview: { updating: boolean; problem: string | null },
): string {
  if (!clicks.length) return 'No points yet';
  const points = `${clicks.length} of ${MAX_REPART_CLICKS} points`;
  if (preview.updating) return `${points}. Updating the preview…`;
  return preview.problem ? `${points}. No preview: ${preview.problem}` : points;
}

/** The pixel of a view at a position in its picture on screen, however large that is shown. */
export function pixelAt(
  position: { clientX: number; clientY: number },
  picture: { left: number; top: number; width: number; height: number },
  { size }: Pick<RepartViews, 'size'>,
): Click {
  const pixel = (offset: number, length: number) => Math.min(size - 1, Math.max(0, Math.floor(offset / length * size)));
  return [
    pixel(position.clientX - picture.left, picture.width),
    pixel(position.clientY - picture.top, picture.height),
  ];
}

const steps: Partial<Record<string, Click>> = {
  ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],
};

/** Where an arrow key moves the crosshair, or null for any other key. */
export function moveCrosshair([x, y]: Click, key: string, precise: boolean, { size }: Pick<RepartViews, 'size'>): Click | null {
  const step = steps[key];
  if (!step) return null;
  const move = (from: number, direction: number) =>
    Math.min(size - 1, Math.max(0, from + direction * (precise ? 4 : 32)));
  return [move(x, step[0]), move(y, step[1])];
}
