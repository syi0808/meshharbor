import type { ComponentProps } from 'react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

/**
 * A button that starts work and is unavailable while the work runs. Browsers
 * drop focus from a natively disabled button, which sends keyboard users back
 * to the top of the page, so keep it focusable and ignore the press instead.
 */
export function ActionButton({ disabled, className, onClick, ...props }: ComponentProps<typeof Button>) {
  return <Button {...props} aria-disabled={disabled || undefined}
    className={cn('aria-disabled:pointer-events-none aria-disabled:opacity-50', className)}
    onClick={event => { if (disabled) event.preventDefault(); else onClick?.(event); }} />;
}
