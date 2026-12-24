import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Field, FieldDescription, FieldError, FieldLabel } from '@/components/ui/field';
import { Input } from '@/components/ui/input';
import type { MeshHarborApi } from './api';
import { headerToken } from './api-token';

/** Replaces the workbench while an engine started with --require-auth has no accepted token. */
export function SignIn({ api, expired, onSignedIn }: { api: MeshHarborApi; expired: boolean; onSignedIn: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState(expired ? 'The engine no longer accepts the saved token. Enter the current one.' : '');
  useEffect(() => input.current?.focus(), []);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (checking || !input.current) return;
    const token = headerToken(input.current.value);
    setError('');
    if (!token) {
      setError('Enter the token exactly as it is saved.');
      input.current.focus();
      return;
    }
    setChecking(true);
    try {
      if (await api.signIn(token)) {
        onSignedIn();
        return;
      }
      setError('The engine did not accept this token.');
      input.current?.select();
    } catch {
      setError('The local engine did not answer. Check that it is running and try again.');
    }
    setChecking(false);
  }

  return <main className="grid min-h-dvh place-items-center bg-background p-4" data-connection="signed-out">
    <Card className="w-full max-w-sm">
      <CardHeader>
        <CardTitle><h1 className="font-heading text-lg">Sign in to MeshHarbor</h1></CardTitle>
        <CardDescription className="grid gap-2">
          <p>This engine requires an API token.</p>
          <p>The engine shows where the token is saved when it starts. By default this is <code>access/api-token</code> in its data directory. If you set <code>MESHHARBOR_API_TOKEN</code>, use that value.</p>
        </CardDescription>
      </CardHeader>
      <CardContent>
        {/* Uncontrolled, so the token never becomes component state. */}
        <form className="grid gap-4" onSubmit={event => void submit(event)}>
          <Field data-invalid={error ? true : undefined}>
            <FieldLabel htmlFor="api-token">API token</FieldLabel>
            <Input ref={input} id="api-token" type="password" autoComplete="off" autoCapitalize="none" spellCheck={false}
              aria-invalid={error ? true : undefined} aria-describedby="api-token-hint" />
            <FieldDescription id="api-token-hint">Kept in this browser until you forget it in Settings → Connections.</FieldDescription>
            {error && <FieldError>{error}</FieldError>}
          </Field>
          <Button type="submit" aria-disabled={checking || undefined}>{checking ? 'Checking…' : 'Sign in'}</Button>
        </form>
      </CardContent>
    </Card>
  </main>;
}
