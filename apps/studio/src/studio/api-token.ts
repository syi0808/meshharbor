export const API_TOKEN_KEY = 'meshharbor.studio.api-token.v1';

// Local storage belongs to one origin, so another service on this computer at a
// different port cannot read the token. A cookie would be sent to all of them.
// Without storage the token lasts until this page is closed.
let unsaved: string | null = null;

export function loadApiToken(): string | null {
  try { return window.localStorage.getItem(API_TOKEN_KEY) ?? unsaved; }
  catch { return unsaved; }
}

export function saveApiToken(token: string) {
  unsaved = null;
  try { window.localStorage.setItem(API_TOKEN_KEY, token); }
  catch { unsaved = token; }
}

/** Pass the token that was refused, so a newer one from another tab is kept. */
export function forgetApiToken(refused?: string) {
  if (refused !== undefined && loadApiToken() !== refused) return;
  unsaved = null;
  try { window.localStorage.removeItem(API_TOKEN_KEY); }
  catch { /* Nothing was stored. */ }
}

/**
 * The token as it can be sent in a header, or null. Browsers reject other
 * characters with an error that repeats the value, so never let them see it.
 */
export function headerToken(input: string): string | null {
  const token = input.trim();
  return /^[\x20-\x7e]+$/.test(token) ? token : null;
}
