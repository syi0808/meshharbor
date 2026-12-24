import { Item, ItemContent, ItemDescription, ItemGroup, ItemTitle } from '@/components/ui/item';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Disclosure } from './Disclosure';
import type { JobReportCardModel } from './job-report';

/** What a finished operation reported about the shown model. */
export function OperationReport({ report }: { report: JobReportCardModel }) {
  return (
    <Disclosure className="min-w-0 shrink-0 border-t bg-card p-3 text-xs" label={`${report.title} result`} title="Operation report">
      <ScrollArea type="auto" viewportProps={{ tabIndex: 0, role: 'region', 'aria-label': 'Report details', className: 'max-h-48 overscroll-contain pr-2 [&>div]:block!' }}>
        <div className="mt-3 font-medium"><strong>{report.title} complete</strong></div>
        {!report.reportAvailable && <p className="mt-2 text-muted-foreground">The operation completed, but its report payload is missing or unreadable.</p>}
        <ItemGroup className="mt-3 grid grid-cols-2 sm:grid-cols-3" aria-label="Operation metrics">
          {report.metrics.map((metric) => (
            <Item key={metric.label} role="listitem" variant="outline" size="xs" className="min-w-0">
              <ItemContent className="min-w-0 wrap-anywhere">
                <ItemDescription className="line-clamp-none">{metric.label}</ItemDescription>
                <ItemTitle className="line-clamp-none max-w-full">{metric.value}</ItemTitle>
              </ItemContent>
            </Item>
          ))}
        </ItemGroup>
        {report.lists.map((list) => (
          <div className="mt-3 grid gap-1 border-t pt-2 text-muted-foreground [&>ul]:ml-4 [&>ul]:list-disc" key={list.label}>
            <strong>{list.label}</strong>
            {list.state === 'unavailable' && <p>Not reported.</p>}
            {list.state === 'empty' && <p>None reported.</p>}
            {list.state === 'partial' && <p>Some entries were invalid or omitted.</p>}
            {list.values.length > 0 && <ul>{list.values.map((value, index) => <li key={`${index}-${value}`}>{value}</li>)}</ul>}
            {list.omittedCount > 0 && <p>{list.omittedCount.toLocaleString()} additional entries are not shown.</p>}
          </div>
        ))}
        <section className="mt-3 grid gap-1 border-t pt-2 text-muted-foreground [&>ul]:ml-4 [&>ul]:list-disc" aria-label="Warnings">
          <strong>Warnings</strong>
          {report.warningsState === 'unavailable' && <p>{report.warningsMessage}</p>}
          {report.warningsState === 'empty' && <p>No warnings reported.</p>}
          {report.warningFormatIssue && <p>Some warning data was missing or invalid; all readable warning text is listed below.</p>}
          {report.warnings.length > 0 && <ul>{report.warnings.map((warning, index) => <li key={`${index}-${warning}`}>{warning}</li>)}</ul>}
        </section>
        <Disclosure className="mt-3" title="Asset and job IDs">
          <dl className="mt-2 grid gap-1 break-all text-muted-foreground [&>div]:grid [&>div]:grid-cols-[3rem_minmax(0,1fr)]">
            <div><dt>Job</dt><dd><code>{report.jobId}</code></dd></div>
            <div><dt>Input</dt><dd><code>{report.inputAssetId ?? 'Not reported'}</code></dd></div>
            <div><dt>Result</dt><dd><code>{report.resultAssetId ?? 'Not reported'}</code></dd></div>
          </dl>
        </Disclosure>
      </ScrollArea>
    </Disclosure>
  );
}
