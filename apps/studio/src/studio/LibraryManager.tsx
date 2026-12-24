import { useEffect, useState } from 'react';
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle, AlertDialogTrigger } from '@/components/ui/alert-dialog';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import type { MeshHarborApi } from './api';
import { formatSize } from './inventory';
import { notify } from './notify';
import type { Asset, LibraryAction, LibraryStatus } from './types';

export function LibraryManager({ api, selected, disabled, onChange, onEmptied }: {
  api: MeshHarborApi;
  selected: Asset | null;
  disabled: boolean;
  onChange: (asset: Asset) => Promise<void>;
  onEmptied: () => Promise<void>;
}) {
  const [open, setOpen] = useState(false);
  const [status, setStatus] = useState<LibraryStatus | null>(null);
  const [name, setName] = useState('');
  const [pending, setPending] = useState(false);
  const [revision, setRevision] = useState(0);
  const [problem, setProblem] = useState('');
  const label = selected?.model?.name ?? selected?.name ?? '';

  useEffect(() => { if (open) setName(label); }, [open, label, selected?.id]);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setProblem('');
    setStatus(null);
    void api.library(undefined, controller.signal).then(page => {
      if (!controller.signal.aborted) setStatus(page);
    }).catch(error => { if (!controller.signal.aborted) setProblem(error.message); });
    return () => controller.abort();
  }, [api, open, revision]);

  async function change(id: string, action: LibraryAction) {
    setPending(true);
    setProblem('');
    try {
      await onChange(await api.organize(id, action));
      setRevision(value => value + 1);
      notify('success', action.action === 'trash' ? 'Moved to Trash.' : action.action === 'restore' ? 'Restored to inventory.' : 'Model renamed.');
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Could not update the library.');
    } finally {
      setPending(false);
    }
  }

  async function emptyTrash(shown: LibraryStatus) {
    setPending(true);
    setProblem('');
    try {
      await api.emptyTrash(shown.trash_count);
      notify('success', 'Trash emptied.');
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Could not empty Trash.');
    }
    // Some files may be gone even if others could not be deleted.
    await onEmptied();
    try {
      setStatus(await api.library());
    } catch {
      setStatus(null);
    }
    setPending(false);
  }

  async function more() {
    if (!status?.next_cursor) return;
    setPending(true);
    try {
      const page = await api.library(status.next_cursor);
      setStatus({ ...page, trash: [...status.trash, ...page.trash] });
    } catch (error) {
      setProblem(error instanceof Error ? error.message : 'Could not load Trash.');
    } finally {
      setPending(false);
    }
  }

  return <Dialog open={open} onOpenChange={value => { if (!pending) setOpen(value); }}>
    <DialogTrigger asChild><Button size="sm" variant="outline" disabled={disabled} aria-label="Manage library">Manage</Button></DialogTrigger>
    <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-auto">
      <DialogHeader>
        <DialogTitle>Manage library</DialogTitle>
        <DialogDescription>{status
          ? `${formatSize(status.stored_bytes)} stored · ${formatSize(status.trash_bytes)} in unshared Trash files`
          : problem ? 'Library storage' : 'Checking storage…'}</DialogDescription>
      </DialogHeader>
      {status && status.pending_deletions > 0 && <p role="status" className="text-sm">
        Pending file deletions: {status.pending_deletions}. Check file access, then empty Trash again.
      </p>}
      {problem && <p role="alert" className="text-destructive wrap-anywhere">{problem}
        <Button variant="link" size="sm" onClick={() => setRevision(value => value + 1)}>Reload</Button></p>}
      {selected && !selected.trashed ? <section className="grid min-w-0 gap-2 rounded-lg border p-3">
        {selected.model ? <form className="grid gap-2" onSubmit={event => {
          event.preventDefault();
          void change(selected.id, { action: 'rename', name });
        }}>
          <label htmlFor="library-name" className="font-medium">Model name</label>
          <div className="flex gap-2">
            <Input id="library-name" value={name} disabled={pending} onChange={event => setName(event.target.value)} />
            <Button size="sm" disabled={pending || !name.trim() || label === name.trim()}>Rename</Button>
          </div>
          <p className="text-muted-foreground">Changes apply to all versions. Original filenames stay the same.</p>
        </form> : <p className="wrap-anywhere">{label}</p>}
        <Button className="justify-self-start" size="sm" variant="outline" disabled={pending}
          onClick={() => void change(selected.id, { action: 'trash' })}>Move to Trash</Button>
      </section> : <p className="text-muted-foreground">Select a model or image in inventory to manage it.</p>}
      {status && <section className="grid min-w-0 gap-2">
        <h3 className="font-medium">Trash ({status.trash_count})</h3>
        {status.trash.map(item => <div key={item.id} className="flex min-w-0 items-center justify-between gap-2">
          <span className="wrap-anywhere">{item.name} <span className="text-muted-foreground">{item.kind === 'mesh' ? `· ${item.versions} version(s)` : '· Image'}</span>
            {item.required_by && <span className="block text-muted-foreground">Required by {item.required_by}. Restore this image before emptying Trash.</span>}
          </span>
          <Button size="sm" variant="outline" disabled={pending} onClick={() => void change(item.id, { action: 'restore' })}>Restore</Button>
        </div>)}
        {status.next_cursor && <Button size="sm" variant="outline" disabled={pending} onClick={() => void more()}>Show more</Button>}
        {(status.trash_count > 0 || status.pending_deletions > 0) && <AlertDialog>
          <AlertDialogTrigger asChild><Button className="justify-self-start" size="sm" variant="destructive"
            disabled={pending || status.trash.some(item => item.required_by)}>Empty Trash</Button></AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>{status.trash_count > 0
                ? `Permanently delete ${status.trash_count} item${status.trash_count === 1 ? '' : 's'}?`
                : 'Delete the remaining files?'}</AlertDialogTitle>
              <AlertDialogDescription>
                Every version of the models in Trash is deleted, which frees {formatSize(status.trash_bytes)}. This cannot be undone. Files that other models use and the job history are kept.
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>Keep items</AlertDialogCancel>
              <AlertDialogAction variant="destructive" onClick={() => void emptyTrash(status)}>Delete permanently</AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>}
      </section>}
      <details className="grid gap-2 text-xs text-muted-foreground">
        <summary className="cursor-pointer">Back up or restore the library</summary>
        <p>Run locally using new destination folders. Snapshots include history but not keys or runtimes.</p>
        <code className="block wrap-anywhere">meshharbor library backup ./snapshot<br />meshharbor --data-dir ./restored library restore ./snapshot</code>
      </details>
    </DialogContent>
  </Dialog>;
}
