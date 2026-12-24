import { ArrowDownIcon, ArrowUpIcon, ArrowUpRightIcon, ArrowsClockwiseIcon, CubeIcon, ListChecksIcon } from '@phosphor-icons/react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { Item, ItemActions, ItemContent, ItemDescription, ItemGroup, ItemTitle } from '@/components/ui/item';
import { Progress } from '@/components/ui/progress';
import { Spinner } from '@/components/ui/spinner';
import { savedJobAssetId, canRecoverCloudJob, isActiveJob, isGenerationOperation, isJobCancellable, isJobRetryable, type MeshHarborApi } from './api';
import { pollEngine, type EngineEvents } from './engine-events';
import { JOB_PAGE_SIZE, formatDuration, generationJobName, jobStage, jobTiming, lastGenerationStage, mergeJobRecords, remainingTime, stagePercent } from './job-activity';
import { JobListItem } from './JobListItem';
import { notify } from './notify';
import type { Job } from './types';

export interface StudioActivity {
  title: string;
  stage: string;
  startedAt: number;
}

function useJobClock(ticking: boolean) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!ticking) return;
    const update = () => setNow(Date.now());
    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [ticking]);
  return now;
}

export function PendingGenerationCards({ jobs, sources, selectedId, onSelect }: {
  jobs: Job[];
  sources: ReadonlyMap<string, string>;
  selectedId: string | null;
  onSelect: (job: Job) => void;
}) {
  if (!jobs.length) return null;
  return <section aria-label="Models in progress" className="grid min-w-0 gap-2">
    <h3 className="flex items-center gap-2 text-xs font-medium">
      In progress <Badge variant="secondary">{jobs.length}</Badge>
    </h3>
    <div className="grid min-w-0 grid-cols-2 gap-2 @min-[380px]:grid-cols-3 max-[330px]:grid-cols-1">
      {jobs.map(job => {
        const name = generationJobName(job, sources);
        return <button key={job.id} type="button" aria-pressed={job.id === selectedId} onClick={() => onSelect(job)}
          aria-label={`Select pending model ${name}`}
          className="min-w-0 overflow-hidden rounded-xl border bg-card text-left text-card-foreground outline-none hover:border-primary/70 focus-visible:ring-2 focus-visible:ring-ring aria-pressed:border-primary aria-pressed:ring-1 aria-pressed:ring-primary">
          <span className="relative grid aspect-square w-full place-items-center overflow-hidden border-b bg-muted/60">
            <CubeIcon className="size-10 text-primary/60" weight="duotone" aria-hidden="true" />
            <Badge className="absolute inset-x-1.5 bottom-1.5 mx-auto max-w-full" variant="secondary">
              <Spinner aria-hidden="true" /> {job.state === 'queued' ? 'Queued' : job.state === 'cancelling' ? 'Stopping' : job.parameters?.recovery_of ? 'Recovering' : 'Generating'}
            </Badge>
          </span>
          <span className="grid min-w-0 gap-1 p-2">
            <span className="truncate font-medium" title={name}>{name}</span>
            <span className="truncate text-muted-foreground" title={jobStage(job)}>{jobStage(job)}</span>
          </span>
        </button>;
      })}
    </div>
  </section>;
}

function olderCursor(page: Job[]) {
  return page.length === JOB_PAGE_SIZE ? page[page.length - 1].id : null;
}

export function JobsPanel({ api, events, jobs, historyPage, localActivities, focusedJobId, selectedGeneration, connection, loaded, unavailable, resultBlocked, retryBlocked,
  operationLabel, onReconnect, onRefresh, onLoadOlder, onViewResult, onStop, onDetails, onRetry }: {
  api: MeshHarborApi;
  events: EngineEvents;
  jobs: Job[];
  historyPage: Job[];
  localActivities: StudioActivity[];
  focusedJobId: string | null;
  selectedGeneration: Job | null;
  connection: 'disconnected' | 'connecting' | 'connected';
  loaded: boolean;
  unavailable: boolean;
  resultBlocked: boolean;
  retryBlocked: boolean;
  operationLabel: (operation: string) => string;
  onReconnect: () => void;
  onRefresh: () => Promise<void>;
  onLoadOlder: (before: string) => Promise<Job[]>;
  onViewResult: (id: string) => void;
  onStop: (job: Job, trigger: HTMLButtonElement) => void;
  onRetry: (job: Job, trigger: HTMLButtonElement) => void;
  onDetails: (job: Job, trigger: HTMLButtonElement) => void;
}) {
  const [historyCache, setHistoryCache] = useState<Job[]>([]);
  const [pagination, setPagination] = useState(() => ({ head: historyPage, before: olderCursor(historyPage) }));
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [queue, setQueue] = useState<string[]>([]);
  const [reordering, setReordering] = useState(false);
  const queueRevision = useRef(0);
  const queueEditing = useRef(false);
  const focusRow = useRef<HTMLDivElement>(null);
  const queueById = new Map(jobs.filter(job => isGenerationOperation(job.operation) && job.state === 'queued').map(job => [job.id, job]));
  const hasQueuedGeneration = queueById.size > 0;
  const queued = queue.flatMap(id => { const job = queueById.get(id); return job ? [job] : []; });
  const localQueue = queued.filter(job => !job.parameters?.provider);
  const cloudQueue = queued.filter(job => job.parameters?.provider);
  const queuedIds = new Set(queued.map(job => job.id));
  const active = jobs.filter(job => isActiveJob(job) && !queuedIds.has(job.id));
  const history = useMemo(() => mergeJobRecords(jobs.filter(job => !isActiveJob(job)), historyCache), [jobs, historyCache]);
  const inFeed = jobs.some(job => job.id === focusedJobId) || history.some(job => job.id === focusedJobId);
  // View in Jobs can target a completion beyond the current history cursor.
  const pinned = !inFeed && selectedGeneration?.id === focusedJobId ? selectedGeneration : null;
  const focused = inFeed || Boolean(pinned);
  const activeCount = active.length + localActivities.length;
  const now = useJobClock(activeCount > 0 || queued.length > 0);
  useEffect(() => {
    const completed = mergeJobRecords(historyPage, jobs.filter(job => !isActiveJob(job)));
    setHistoryCache(current => mergeJobRecords(completed, current));
  }, [historyPage, jobs]);
  useEffect(() => {
    // Only server pages prove continuity. A burst of completions can leave a
    // gap before the cached rows, even when we had reached the end earlier.
    setPagination(current => {
      const previous = new Set(current.head.map(job => job.id));
      const contiguous = historyPage.some(job => previous.has(job.id));
      return { head: historyPage, before: contiguous ? current.before : olderCursor(historyPage) };
    });
  }, [historyPage]);
  useEffect(() => {
    if (focused) focusRow.current?.scrollIntoView({ block: 'nearest' });
  }, [focused, focusedJobId]);

  useEffect(() => {
    if (connection !== 'connected' || !hasQueuedGeneration) {
      setQueue([]);
      return;
    }
    const controller = new AbortController();
    const polling = pollEngine(events, 1000, async () => {
      const revision = queueRevision.current;
      if (!queueEditing.current) {
        try {
          const order = await api.generationQueue(controller.signal);
          if (!controller.signal.aborted && revision === queueRevision.current) setQueue(order);
        } catch {
          if (!controller.signal.aborted && revision === queueRevision.current) setQueue([]);
        }
      }
    });
    return () => { controller.abort(); polling.stop(); };
  }, [api, connection, events, hasQueuedGeneration]);

  async function moveQueued(job: Job, neighbor: Job) {
    if (queueEditing.current) return;
    queueEditing.current = true;
    queueRevision.current += 1;
    setReordering(true);
    try {
      setQueue(await api.swapGenerationQueue(job.id, neighbor.id));
      notify('success', 'Generation queue updated.');
    } catch (cause) {
      notify('error', 'Could not update the generation queue.', cause instanceof Error ? cause.message : undefined);
    } finally {
      queueEditing.current = false;
      setReordering(false);
    }
  }

  async function loadOlder() {
    const { before } = pagination;
    if (!before || loadingOlder) return;
    setLoadingOlder(true);
    try {
      const next = await onLoadOlder(before);
      setHistoryCache(current => mergeJobRecords(current, next));
      setPagination(current => current.before === before ? { ...current, before: olderCursor(next) } : current);
    } catch (cause) {
      notify('error', cause instanceof Error ? cause.message : 'Could not load older jobs.');
    } finally {
      setLoadingOlder(false);
    }
  }

  function renderJob(job: Job, position?: number, lane: Job[] = []) {
    const { label, duration, queuedFor } = jobTiming(job, now);
    const lastStage = job.state === 'failed' ? lastGenerationStage(job) : undefined;
    const selected = job.id === focusedJobId;
    const percent = stagePercent(job);
    const remaining = remainingTime(job, now);
    // Jobs that were requested together differ only in their seed.
    const variant = job.parameters?.batch_id && `Seed ${job.parameters.seed ?? 0}`;
    return <JobListItem key={job.id} job={job} title={job.parameters?.recovery_of ? 'Recover cloud download' : operationLabel(job.operation)} showUpdated selected={selected} onDetails={onDetails}
      detail={<div ref={selected ? focusRow : undefined} className="grid min-w-0 gap-1">
        {(job.input_asset_name || variant) && <ItemDescription className="line-clamp-none wrap-anywhere">
          {[job.input_asset_name, variant].filter(Boolean).join(' · ')}
        </ItemDescription>}
        <ItemDescription className="line-clamp-none wrap-anywhere">
          {position !== undefined ? `#${position + 1} in queue` : jobStage(job)}{lastStage && ` · Last stage: ${lastStage}`}
        </ItemDescription>
        {percent !== null && <Progress value={percent} aria-label={`${jobStage(job)}: ${percent}%`} />}
        {job.result?.export_warning && <p className="wrap-anywhere">{job.result.export_warning}</p>}
        <p className="flex flex-wrap gap-x-2 tabular-nums text-muted-foreground">
          <span>{label}: {duration}</span>
          {remaining && <span>{remaining}</span>}
          {queuedFor && <span>Queued for: {queuedFor}</span>}
        </p>
      </div>}>
      {position !== undefined && <>
        <Button variant="ghost" size="icon-sm" aria-label="Move earlier" disabled={position === 0 || reordering || connection !== 'connected'}
          onClick={() => void moveQueued(job, lane[position - 1])}><ArrowUpIcon aria-hidden="true" /></Button>
        <Button variant="ghost" size="icon-sm" aria-label="Move later" disabled={position === lane.length - 1 || reordering || connection !== 'connected'}
          onClick={() => void moveQueued(job, lane[position + 1])}><ArrowDownIcon aria-hidden="true" /></Button>
      </>}
      {isJobCancellable(job) && <Button variant="outline" size="sm" disabled={connection !== 'connected'} onClick={event => onStop(job, event.currentTarget)}>{position !== undefined ? 'Remove from queue' : 'Stop job'}</Button>}
      {canRecoverCloudJob(job) && <Button variant="outline" size="sm" disabled={retryBlocked || connection !== 'connected'}
        onClick={event => onRetry(job, event.currentTarget)}>Retry download</Button>}
      {isJobRetryable(job) && <Button variant="outline" size="sm" disabled={retryBlocked || connection !== 'connected'}
        onClick={event => onRetry(job, event.currentTarget)}>Retry job</Button>}
      {(savedJobAssetId(job) || (job.state === 'failed' && job.input_asset_id)) &&
        <Button variant="ghost" size="sm" onClick={() => onViewResult(job.id)}
          disabled={resultBlocked || connection !== 'connected'}>{savedJobAssetId(job) ? 'View result' : 'View input'} <ArrowUpRightIcon aria-hidden="true" /></Button>}
    </JobListItem>;
  }

  return <div className="grid min-w-0 gap-3 p-3 text-xs">
      {unavailable && <p role="status">Job updates unavailable. Retrying automatically.</p>}
      <div className="flex justify-end">
        <Button variant="outline" size="sm" disabled={refreshing || connection === 'connecting'} onClick={() => {
          if (connection === 'disconnected') onReconnect();
          else { setRefreshing(true); void onRefresh().finally(() => setRefreshing(false)); }
        }}>
          {refreshing || connection === 'connecting' ? <Spinner aria-hidden="true" /> : <ArrowsClockwiseIcon aria-hidden="true" />}
          {connection === 'disconnected' ? 'Reconnect' : 'Refresh'}
        </Button>
      </div>
      {pinned && <Card size="sm" role="region" aria-labelledby="jobs-selected">
        <CardHeader><CardTitle id="jobs-selected" role="heading" aria-level={2}>Selected job</CardTitle></CardHeader>
        <CardContent><ItemGroup>{renderJob(pinned)}</ItemGroup></CardContent>
      </Card>}
      <Card size="sm" role="region" aria-labelledby="jobs-active">
        <CardHeader>
          <CardTitle id="jobs-active" className="flex items-center gap-2" role="heading" aria-level={2}>
            In progress <Badge variant="secondary">{activeCount}</Badge>
          </CardTitle>
        </CardHeader>
        <CardContent className="grid gap-3">
          {activeCount > 0 ? <ItemGroup>
            {localActivities.map(activity => <Item key={activity.title} role="listitem" variant="outline" size="xs">
              <ItemContent>
                <ItemTitle>{activity.title}</ItemTitle>
                <ItemDescription className="line-clamp-none wrap-anywhere">{activity.stage}</ItemDescription>
                <p className="tabular-nums text-muted-foreground">Elapsed: {formatDuration(now - activity.startedAt)}</p>
              </ItemContent>
              <ItemActions><Badge variant="outline"><Spinner aria-hidden="true" /> Running</Badge></ItemActions>
            </Item>)}
            {active.map(job => renderJob(job))}
          </ItemGroup> : <Empty>
            <EmptyHeader>
              <EmptyMedia variant="icon"><ListChecksIcon aria-hidden="true" /></EmptyMedia>
              <EmptyTitle>{unavailable ? 'Activity unknown' : loaded ? 'Nothing in progress' : connection === 'disconnected' ? 'Engine unavailable' : 'Checking the local engine…'}</EmptyTitle>
            </EmptyHeader>
          </Empty>}
        </CardContent>
      </Card>
      {queued.length > 0 && <Card size="sm" role="region" aria-labelledby="jobs-queue">
        <CardHeader><CardTitle id="jobs-queue" role="heading" aria-level={2} className="flex items-center gap-2">
          Generation queue <Badge variant="secondary">{queued.length}</Badge>
        </CardTitle></CardHeader>
        <CardContent className="grid gap-3">
          {[localQueue, cloudQueue].map((lane, index) => lane.length > 0 && <div key={index} className="grid gap-1">
            <h3 className="font-medium">{index === 0 ? 'Local' : 'Cloud'}</h3>
            <ItemGroup>{lane.map((job, position) => renderJob(job, position, lane))}</ItemGroup>
          </div>)}
        </CardContent>
      </Card>}
      <Card size="sm" role="region" aria-labelledby="jobs-history">
        <CardHeader><CardTitle id="jobs-history" role="heading" aria-level={2}>History</CardTitle></CardHeader>
        <CardContent className="grid gap-3">
          {history.length > 0 ? <ItemGroup>{history.map(job => renderJob(job))}</ItemGroup> : <Empty>
            <EmptyHeader><EmptyDescription>{loaded ? 'No finished jobs yet.' : 'Job history is not available yet.'}</EmptyDescription></EmptyHeader>
          </Empty>}
          {pagination.before && <Button variant="outline" size="sm" className="justify-self-start"
            disabled={loadingOlder || connection !== 'connected'} onClick={() => void loadOlder()}>{loadingOlder ? 'Loading…' : 'Load older jobs'}</Button>}
        </CardContent>
      </Card>
  </div>;
}
