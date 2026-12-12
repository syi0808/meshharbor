import { useEffect, useState, type ComponentProps } from 'react';
import { Button } from '@/components/ui/button';
import { Spinner } from '@/components/ui/spinner';

type Renderer = typeof import('./ModelPreview').ModelPreview;

// Keep the rest of Studio usable while loading Three.js. Mount as soon as
// the module resolves, without holding the preview behind a suspense delay.
export function PreviewSurface(props: ComponentProps<Renderer>) {
  const [Preview, setPreview] = useState<Renderer | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (failed || Preview) return;
    let current = true;
    void import('./ModelPreview').then(module => {
      if (current) setPreview(() => module.ModelPreview);
    }).catch(() => { if (current) setFailed(true); });
    return () => { current = false; };
  }, [failed, Preview]);

  if (Preview) return <Preview {...props} />;
  if (failed) return <div className="m-auto grid justify-items-center gap-2">
    <p>Could not load the preview renderer.</p>
    <Button variant="outline" size="sm" onClick={() => setFailed(false)}>Retry preview</Button>
  </div>;
  return <Spinner role="status" aria-label="Opening preview" className="m-auto" />;
}
