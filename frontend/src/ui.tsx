import { useCallback, useEffect, useId, useState, type ReactNode } from 'react'
import { AlertCircle, ArrowDown, ArrowUpRight, Inbox, RefreshCw } from 'lucide-react'
import { api, type Job, type Metrics } from './api'

export const names: Record<string, string> = {
  worker_health: 'Worker health', classical_training: 'Classical ML', neural_training: 'Neural network',
  llm_fine_tuning: 'LLM fine-tuning', rag_evaluation: 'RAG evaluation', agent_execution: 'Agent execution',
}

export function useQuery<T>(path: string | null, period = 0) {
  const [data, setData] = useState<{ path: string; value: T }>()
  const [error, setError] = useState<{ path: string; value: string }>()
  const [revision, setRevision] = useState(0)
  const refresh = useCallback(() => setRevision(value => value + 1), [])
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      if (!document.hidden || !period) {
        try {
          const value = await api<T>(path!, { signal: controller.signal })
          if (controller.signal.aborted) return
          setData({ path: path!, value })
          setError(undefined)
        } catch (error) {
          if (!controller.signal.aborted) setError({ path: path!, value: String((error as Error).message) })
        }
      }
      if (period && !controller.signal.aborted) timer = setTimeout(load, period)
    }
    void load()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [path, period, revision])
  return { data: data?.path === path ? data.value : undefined,
    error: error?.path === path ? error.value : undefined, refresh }
}

export function PageHeader({ title, description, action }: { title: string; description: string; action?: ReactNode }) {
  return <header className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{action}</header>
}

export function Card({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  const label = useId()
  return <section className="card" aria-labelledby={label}><header className="card-heading"><h2 id={label}>{title}</h2>{action}</header>{children}</section>
}

export function ErrorNotice({ message, retry }: { message: string; retry?: () => void }) {
  return <div className="error" role="alert"><AlertCircle size={17} /> <span>{message}</span>
    {retry && <button className="text-button" onClick={retry}><RefreshCw size={14} /> Retry</button>}</div>
}

export function Pending({ error, retry, empty }: { error?: string; retry?: () => void; empty?: string }) {
  return error ? <ErrorNotice message={error} retry={retry} /> :
    <div className="empty" role="status">{empty && <Inbox size={21} />}{empty || 'Loading…'}</div>
}

export function Badge({ status }: { status: string }) {
  return <span className={'badge badge-' + status.replace(/[^a-z]/g, '')}><i />{status.replaceAll('_', ' ')}</span>
}

export function time(value: string | null | undefined): string {
  return value ? new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value)) : '—'
}
export const number = (value: unknown, digits = 3) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—'
export const pct = (value: number | null | undefined) => typeof value === 'number' ? number(value * 100, 1) + '%' : '—'
export const shortId = (id: string) => id.slice(0, 8)
export const titleCase = (value: string) => value.replaceAll('_', ' ').replace(/^./, x => x.toUpperCase())
export const canCancel = (job: Job) => ['pending', 'queued', 'running', 'retrying'].includes(job.status) && !job.cancellation_requested

export function Progress({ value }: { value: number }) {
  return <div className="progress"><progress max={100} value={value} aria-label="Completed training progress" /><span>{value}%</span></div>
}

export function JobTable({ jobs, select }: { jobs: Job[]; select?: (id: string) => void }) {
  if (!jobs.length) return <Pending empty="No jobs match this view." />
  return <div className="table-wrap"><table><thead><tr><th>Workload</th><th>Status</th><th>Progress</th><th>Priority</th><th>Submitted</th><th><span className="sr-only">Job details</span></th></tr></thead>
    <tbody>{jobs.map(job => <tr key={job.id}>
      <td><strong>{names[job.job_type] || job.job_type}</strong><small className="mono">{shortId(job.id)}</small></td>
      <td><Badge status={job.status} /></td><td><Progress value={job.progress} /></td>
      <td>{job.priority}</td><td className="muted">{time(job.created_at)}</td>
      <td>{select
        ? <button className="icon-button" aria-label={'View job ' + shortId(job.id)} onClick={() => select(job.id)}><ArrowUpRight size={17} /></button>
        : <a className="icon-button" aria-label={'View job ' + shortId(job.id)} href={'#/jobs/' + job.id}><ArrowUpRight size={17} /></a>}</td>
    </tr>)}</tbody></table></div>
}

export function JsonDetails({ value, title = 'Record details' }: { value: unknown; title?: string }) {
  return <details className="json"><summary>{title}</summary><pre>{JSON.stringify(value, null, 2)}</pre></details>
}

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return <dl className="facts">{items.map(([label, value], i) => <div key={label + i}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
}

export function MetricList({ data, fields }: { data: Metrics; fields: string[] }) {
  const metrics = fields.filter(key => typeof data[key] === 'number')
  return metrics.length ? <Facts items={metrics.map(key => [
    titleCase(key), key.includes('accuracy') ? pct(data[key] as number) : number(data[key]),
  ])} /> : null
}

export function LossChart({ training, validation }: { training: unknown; validation: unknown }) {
  const values = (value: unknown): number[] =>
    Array.isArray(value) && value.every(item => typeof item === 'number' && Number.isFinite(item)) ? value : []
  const series = [values(training), values(validation)]
  const all = series.flat()
  if (!all.length) return null
  const low = Math.min(...all), high = Math.max(...all)
  const epochs = Math.max(...series.map(line => line.length))
  const y = (value: number) => 12 + (high - value) / (high - low || 1) * 100
  const x = (index: number) => 16 + index / Math.max(1, epochs - 1) * 368
  return <figure className="loss-chart">
    <figcaption><strong>Loss by epoch</strong><span><i className="line training" />Training <i className="line validation" />Validation</span></figcaption>
    <svg viewBox="0 0 400 125" role="img" aria-label={'Loss across ' + epochs + ' completed epochs'}>
      {[12, 62, 112].map(height => <line key={height} x1="16" x2="384" y1={height} y2={height} className="gridline" />)}
      {series.map((line, index) => <g key={index} className={index ? 'validation' : 'training'}>
        <polyline points={line.map((point, i) => x(i) + ',' + y(point)).join(' ')} />
        {line.length === 1 && <circle cx={x(0)} cy={y(line[0])} r="3" />}
      </g>)}
    </svg>
    <div className="chart-axis"><span>Epoch 1</span><span>{number(low)}–{number(high)} loss</span><span>Epoch {epochs}</span></div>
  </figure>
}

export function More({ offset, hasMore, move, step = 20 }: { step?: number; offset: number; hasMore: boolean; move: (offset: number) => void }) {
  return <div className="pagination"><button disabled={offset === 0} onClick={() => move(Math.max(0, offset - step))}>Previous</button>
    <button disabled={!hasMore} onClick={() => move(offset + step)}>Next <ArrowDown size={14} /></button></div>
}

export function JobOptions() {
  return <details className="wide job-options">
    <summary>Job priority and retries</summary>
    <div className="form-grid">
      <label>Priority<select name="priority" defaultValue="5">
        {Array.from({ length: 10 }, (_, i) => <option key={i} value={i}>{i}{i === 2 ? ' · High' : i === 5 ? ' · Normal' : i === 8 ? ' · Low' : ''}</option>)}
      </select></label>
      <label>Maximum retries<input type="number" name="max_retries" defaultValue="3" min="0" max="10" required /></label>
    </div>
  </details>
}
