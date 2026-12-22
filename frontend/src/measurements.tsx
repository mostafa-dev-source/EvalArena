import type { Experiment, Metrics } from './api'
import { Badge, Facts, JsonDetails, number, pct, titleCase } from './ui'

export function experimentProtocol(record: Pick<Experiment, 'experiment_type' | 'evaluation_protocol' | 'parameters'>): [string, string] {
  const scoring = record.parameters?.scoring_protocol
  if (!record.evaluation_protocol && record.experiment_type === 'rag_evaluation' && typeof scoring === 'string' && scoring.trim()) {
    return ['Scoring protocol', scoring]
  }
  return ['Protocol', record.evaluation_protocol || '—']
}

export function evaluationStateNotice(state: unknown): string | null {
  if (state === 'unavailable') return 'Correctness is unavailable; no numeric score was produced.'
  if (state === 'failed') return 'The evaluation failed; no numeric result is available.'
  return null
}

export function EvaluationScores({ result }: { result: Metrics }) {
  const state = result.evaluation_state
  const notice = evaluationStateNotice(state)
  const claims = Array.isArray(result.claim_statuses) ? result.claim_statuses : []
  const fields = ['correctness', 'faithfulness', 'relevance', 'exact_match', 'token_f1', 'reference_accuracy', 'completeness']
  return <>
    <div className="detail-heading"><strong>Answer evaluation</strong>
      <Badge status={typeof state === 'string' ? state : 'unknown'} />
      {result.uncertain === true && <Badge status="uncertain" />}
    </div>
    {notice && <p className="card-note" role={state === 'failed' ? 'alert' : 'status'}>{notice}</p>}
    <Facts items={[
      ['Judge', String(result.judge_model ?? '—')], ['Protocol', String(result.scoring_protocol ?? '—')],
      ['Evaluation (ms)', number(result.evaluation_latency_ms)],
    ]} />
    {state !== 'failed' && <Facts items={fields.map(key => [titleCase(key),
      typeof result[key] === 'number' && !(state === 'unavailable' && key === 'correctness') ? pct(result[key]) : '—'])} />}
    {claims.length === 0 && <p className="card-note">No individual claim verdicts were returned for this answer.</p>}
    {claims.length > 0 && <><h3>Claim verification</h3>
      <p className="card-note">Verdicts follow the order of extracted claims. Contradictions conflict with the evidence. Unverified claims lack sufficient support.</p>
      <ol className="claim-list">
      {claims.map((status, i) => <li key={i}>Claim {i + 1} <Badge status={String(status).toLowerCase()} /></li>)}
    </ol></>}
  </>
}

export function AgentReview({ review }: { review: unknown }) {
  if (!review || typeof review !== 'object') return null
  const { findings, unavailable } = review as Metrics
  const messages = [findings, unavailable].flatMap(group => Array.isArray(group)
    ? group.filter((message): message is string => typeof message === 'string') : [])
  if (!messages.length) return null
  return <><h3>Review notes</h3><ul className="claim-list">
    {messages.map((message, i) => <li key={i}>{message}</li>)}
  </ul></>
}

export type Benchmark = {
  id: string; benchmark_type: string; sample_count: number; average_latency_ms: number
  p95_latency_ms: number | null; throughput: number | null; throughput_unit: string | null
  memory_mb: number | null; device: string | null; details: Metrics
}
export type Measurement = { id: string; split: string; name: string; unit: string | null; value: number }

export function BenchmarkTable({ rows }: { rows: Benchmark[] }) {
  if (!rows.length) return null
  return <>
    <h3>Inference benchmarks</h3>
    <div className="table-wrap"><table>
      <thead><tr><th>Benchmark</th><th>Device</th><th>Samples</th><th>Batch</th><th>Mean (ms)</th>
        <th>P95 (ms)</th><th>Throughput</th><th>Memory (MB)</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.id}><td>{titleCase(row.benchmark_type)}</td>
        <td>{row.device ?? '—'}</td><td>{number(row.sample_count)}</td><td>{number(row.details?.batch_size)}</td>
        <td>{number(row.average_latency_ms, 5)}</td><td>{number(row.p95_latency_ms, 5)}</td>
        <td>{row.throughput == null ? '—' : number(row.throughput) + ' ' + (row.throughput_unit ?? '')}</td>
        <td>{number(row.memory_mb)}</td></tr>)}</tbody>
    </table></div>
    {rows.map(row => <JsonDetails key={row.id} title="Benchmark measurements" value={row} />)}
  </>
}

export function VariantTable({ metrics }: { metrics: Measurement[] }) {
  const variants = [['original', 'quantized'], ['uncached', 'cached'], ['validation_before', 'validation_after']]
    .find(pair => pair.every(split => metrics.some(m => m.split === split)))
  if (!variants) return null
  const values = metrics.filter(m => variants.includes(m.split))
  const names = [...new Set(values.map(m => m.name))]
  return <div className="table-wrap"><table><thead><tr><th>Measurement</th>
    {variants.map(split => <th key={split}>{titleCase(split)}</th>)}</tr></thead>
    <tbody>{names.map(name => <tr key={name}><td>{titleCase(name)}</td>
      {variants.map(split => {
        const m = values.find(row => row.name === name && row.split === split)
        return <td key={split}>{!m ? '—' : m.unit === 'ratio' ? pct(m.value) : number(m.value, 5) + ' ' + (m.unit ?? '')}</td>
      })}</tr>)}</tbody></table></div>
}

export function CacheResults({ result }: { result: Metrics }) {
  const cached = result.cached as Metrics
  const uncached = result.uncached as Metrics
  if (!cached || !uncached) return <p role="status">Cache measurements unavailable.</p>
  return <>
    <p className="card-note">{String(result.scope ?? '')}</p>
    <div className="table-wrap"><table><thead><tr><th>Cache</th><th>Calls</th><th>Mean (ms)</th><th>Hit rate</th></tr></thead>
      <tbody><tr><td>Off</td><td>{number(uncached.model_calls)}</td><td>{number(uncached.average_latency_ms, 6)}</td><td>—</td></tr>
        <tr><td>On</td><td>{number(cached.model_calls)}</td><td>{number(cached.average_latency_ms, 6)}</td>
          <td>{pct(cached.cache_hit_rate as number)}</td></tr></tbody></table></div>
  </>
}

export function TrainingResults({ result }: { result: Metrics }) {
  const before = result.before as Metrics | undefined, after = result.after as Metrics | undefined
  return <>
    {result.inference_runs != null && <Facts items={[
      ['Mean latency (ms)', number(result.average_inference_latency_ms, 5)], ['Median (ms)', number(result.inference_latency_ms, 5)],
      ['P95 (ms)', number(result.p95_inference_latency_ms, 5)], ['Rows / second', number(result.inference_rows_per_second)],
      ['Batch size', number(result.inference_batch_size)], ['Runs', number(result.inference_runs)],
    ]} />}
    {result.total_parameters != null && <Facts items={[
      ['Parameters', number(result.total_parameters)], ['Stopped early', result.stopped_early == null ? '—' : result.stopped_early ? 'Yes' : 'No'],
    ]} />}
    {before && after && <><h3>Validation before and after tuning</h3>
      <Facts items={[['Initial loss', number(before.loss)], ['Final loss', number(after.loss)],
        ['Initial perplexity', number(before.perplexity)], ['Final perplexity', number(after.perplexity)],
        ['Trainable parameters', number((result.parameter_info as Metrics)?.trainable_parameters)]]} /></>}
  </>
}
