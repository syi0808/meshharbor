import { useCallback, useRef, useState, type SetStateAction } from 'react';

/** State together with a ref to its latest value, for callbacks that finish after a later update. */
export function useLatestState<T>(initial: T) {
  const [value, setValue] = useState(initial);
  const latest = useRef(value);
  const update = useCallback((next: SetStateAction<T>) => {
    latest.current = typeof next === 'function' ? (next as (current: T) => T)(latest.current) : next;
    setValue(latest.current);
  }, []);
  return [value, update, latest] as const;
}
