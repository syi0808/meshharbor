import type { GenerationInputMode, GenerationTuning } from './types';

// Offline list prices, not a live quote or an account balance.
export const pricingDate = '2026-12-12';
export const pricingLinks = {
  tripo: 'https://developers.tripo3d.ai/en/pricing',
  meshy: 'https://docs.meshy.ai/en/api/pricing',
};
const meshCredits: Record<string, number> = {
  'meshy-75': 20, 'meshy-71': 20, 'meshy-7': 20, 'meshy-6': 20,
  'meshy-6-lite': 5, 'meshy-t2': 5, 'meshy-t25': 5,
};
const tripoCents: Record<string, Record<GenerationInputMode, number>> = {
  'tripo-h31': { text: 10, image: 20 },
  'tripo-h35': { text: 30, image: 30 },
  'tripo-p1': { text: 30, image: 40 },
  'tripo-p2': { text: 100, image: 100 },
};

export function estimateCloudCost(backend: string, mode: GenerationInputMode, options: GenerationTuning = {}): string | null {
  if (Object.hasOwn(meshCredits, backend)) {
    let credits = meshCredits[backend];
    if (options.should_texture !== false) credits += options.texture_resolution === '8k' ? 15 : 10;
    if (options.geometry_resolution === '2k' || options.geometry_resolution === '4k') credits += 5;
    if (options.add_low_poly) credits += 10;
    return `${credits} credits`;
  }
  if (!Object.hasOwn(tripoCents, backend)) return null;
  let cents = tripoCents[backend][mode];
  if (options.texture !== false) {
    cents += options.texture_quality === 'extreme' ? 30 : options.texture_quality === 'detailed' ? 20 : 10;
  }
  if (options.geometry_quality === 'detailed') cents += backend === 'tripo-h35' ? 15 : 20;
  if (options.generate_parts) cents += backend === 'tripo-h35' ? 30 : 20;
  if (options.smart_low_poly) cents += 10;
  if (options.quad && backend === 'tripo-h31') cents += 5;
  const nativeFbx = options.quad && options.output_format === 'fbx';
  if (options.output_format && options.output_format !== 'glb' && !nativeFbx) cents += 5;
  const caveat = backend === 'tripo-p2' && options.quad ? ' before any quad surcharge' : '';
  return `$${(cents / 100).toFixed(2)}${caveat}`;
}
