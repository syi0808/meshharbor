import type { RefObject } from 'react';
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from '@/components/ui/alert-dialog';
import { isGenerationOperation } from './api';
import type { Job } from './types';

interface JobDialogProps {
  target: Job | null;
  /** The button that opened the dialog, which takes focus back if it is still there. */
  trigger: RefObject<HTMLButtonElement | null>;
  focusFallback: () => void;
  onClose: () => void;
  onConfirm: () => void;
}

export function StopJobDialog({ target, stopping, trigger, focusFallback, onClose, onConfirm }: JobDialogProps & { stopping: boolean }) {
  return (
    <AlertDialog open={target !== null} onOpenChange={open => { if (!open && !stopping) onClose(); }}>
      <AlertDialogContent onEscapeKeyDown={event => { if (stopping) event.preventDefault(); }}
        onCloseAutoFocus={event => {
          event.preventDefault();
          const button = trigger.current;
          if (button?.isConnected && !button.disabled && button.getClientRects().length) button.focus();
          else focusFallback();
        }}>
        <AlertDialogHeader>
          <AlertDialogTitle>{target?.state === 'queued' ? 'Remove this queued job?' : 'Stop this job?'}</AlertDialogTitle>
          <AlertDialogDescription>
            {target?.state === 'queued' ? 'Removes the job before it starts.'
              : target?.operation.startsWith('runtime.') ? 'Downloaded files are kept for a retry.'
                : target?.parameters?.provider ? 'Stops waiting in MeshHarbor. The provider may still finish and charge for the task.'
                  : isGenerationOperation(target?.operation ?? '') ? 'Stops the worker without saving a result.'
                  : 'Stops at the next safe checkpoint without saving a result.'}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={stopping}>Keep job</AlertDialogCancel>
          <AlertDialogAction variant="destructive" disabled={stopping} onClick={event => {
            event.preventDefault();
            onConfirm();
          }}>{stopping ? 'Requesting stop…' : target?.state === 'queued' ? 'Remove from queue' : 'Stop job'}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

export function RetryJobDialog({ target, busy, disabled, trigger, focusFallback, onClose, onConfirm }: JobDialogProps & {
  busy: boolean;
  disabled: boolean;
}) {
  return (
    <AlertDialog open={target !== null} onOpenChange={open => { if (!open && !busy) onClose(); }}>
      <AlertDialogContent onCloseAutoFocus={event => {
        event.preventDefault();
        const button = trigger.current;
        if (button?.isConnected && !button.disabled) button.focus();
        else focusFallback();
      }}>
        <AlertDialogHeader>
          <AlertDialogTitle>{target?.parameters?.provider ? 'Retry this download?' : 'Retry this job?'}</AlertDialogTitle>
          <AlertDialogDescription>
            {target?.parameters?.provider
              ? 'Check the existing provider task and download missing files only. This does not submit a new generation or conversion.'
              : 'With the same input and settings, this starts a new attempt and keeps the previous record.'}
            {target?.operation.startsWith('runtime.') && ' The attempt may download large files and reuses available cached data.'}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={busy}>Cancel</AlertDialogCancel>
          <AlertDialogAction disabled={busy || disabled} onClick={event => {
            event.preventDefault();
            onConfirm();
          }}>{busy ? 'Starting…' : target?.parameters?.provider ? 'Retry download' : 'Retry job'}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
