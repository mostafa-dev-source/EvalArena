import { useState, type FormEvent } from 'react'
import { post, type Metrics } from './api'
import { Card, ErrorNotice, Facts, JsonDetails, Pending, number, pct, useQuery } from './ui'

type RetrievalScores = {
  k: number; precision_at_k: number; recall_at_k: number; hit_rate_at_k: number; mrr: number; ndcg_at_k: number
}

const ids = (value: FormDataEntryValue | null) => String(value ?? '').split(/\r?\n/).map(id => id.trim()).filter(Boolean)

type Ranking = { chunk_ids: string[]; retrieval_time: number; quarantined_count: number; omitted_for_budget: number }

export function RetrievalMetrics({ ranked, cutoff = 3 }: { ranked?: string[]; cutoff?: number }) {
  const [search, setSearch] = useState<Ranking>()
  const [retrieving, setRetrieving] = useState(false)
  const [scores, setScores] = useState<RetrievalScores>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function retrieve(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    setRetrieving(true); setScores(undefined); setSearch(undefined); setError('')
    try {
      setSearch(await post('/rag/retrieval', {
        question: data.get('question'), top_k: 10, min_score: Number(data.get('min_score')),
      }))
    } catch (err) { setError((err as Error).message) }
    finally { setRetrieving(false) }
  }
  const ranking = ranked ?? search?.chunk_ids
  async function score(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const retrieved = ranking ?? ids(form.get('retrieved'))
    const relevant = ids(form.get('relevant'))
    setBusy(true); setScores(undefined); setError('')
    try {
      if (!relevant.length) throw Error('Enter at least one known relevant chunk ID.')
      setScores(await post('/evaluate/retrieval', { k: Number(form.get('k')), cases: [{ retrieved, relevant }] }))
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }
  return <div className="equal-panels">
    <Card title="Retrieval quality">
      {!ranked && <form className="form-grid" onSubmit={retrieve} onChange={() => {
        setSearch(undefined); setScores(undefined); setError('')
      }}>
        <label className="wide">Search the index<input name="question" maxLength={2000} disabled={busy || retrieving} required /></label>
        <label>Minimum score<input type="number" name="min_score" min="-1" max="1" step="any" defaultValue="0.3" required disabled={busy || retrieving} /></label>
        <button className="form-bottom" disabled={busy || retrieving}>{retrieving ? 'Searching…' : 'Retrieve up to 10'}</button>
      </form>}
      {search && <Facts items={[['Returned', search.chunk_ids.length], ['Retrieval (s)', number(search.retrieval_time, 4)],
        ['Quarantined', search.quarantined_count], ['Over budget', search.omitted_for_budget]]} />}
      <p className="card-note">{ranked ? 'Score the sources returned with this answer, in the order shown.' :
        search ? 'These results exclude quarantined and over-budget passages.' :
        'Search above or enter a ranking manually. A blank list means the search returned no results.'} Enter one unique chunk ID per line.</p>
      <form className="form-grid" onSubmit={score} onChange={() => { setScores(undefined); setError('') }}>
        <label className="wide">Ranked chunk IDs<textarea name="retrieved" rows={3} key={search ? 'search' : 'manual'} defaultValue={ranking?.join('\n')}
          readOnly={ranking !== undefined} maxLength={2570} disabled={busy} /></label>
        <label className="wide">Relevant chunk IDs<textarea name="relevant" rows={3} required maxLength={25700} disabled={busy} /></label>
        <label>Rank cutoff (k)<input type="number" name="k" min="1" max="10" defaultValue={cutoff} required disabled={busy} /></label>
        <button className="primary form-bottom" disabled={busy || retrieving}>{busy ? 'Scoring…' : 'Score retrieval'}</button>
      </form>
      {error && <ErrorNotice message={error} />}
    </Card>
    <Card title="Ranking metrics">
      {scores ? <>
        <Facts items={[[`Precision @ ${scores.k}`, pct(scores.precision_at_k)], [`Recall @ ${scores.k}`, pct(scores.recall_at_k)],
          [`Hit rate @ ${scores.k}`, pct(scores.hit_rate_at_k)], [`MRR @ ${scores.k}`, number(scores.mrr, 4)],
          [`nDCG @ ${scores.k}`, number(scores.ndcg_at_k, 4)]]} />
        <p className="card-note">Precision uses the requested cutoff as its denominator. MRR reflects the first relevant rank. nDCG gives more weight to higher ranks.</p>
        <JsonDetails title="Ranking result" value={scores} />
      </> : <Pending empty={busy ? undefined : 'Provide known relevant IDs to measure this ranking.'} />}
    </Card>
  </div>
}

export function QuantizationResults({ result }: { result: Metrics }) {
  return <>
    <div className="table-wrap"><table>
      <thead><tr><th>Model</th><th>Size (MiB)</th><th>Perplexity</th><th>Mean (ms)</th><th>P95 (ms)</th></tr></thead>
      <tbody>{['original', 'quantized'].map(variant => {
        const timings = result[variant + '_performance'] as Metrics | undefined
        return <tr key={variant}><td>{variant === 'original' ? 'Original' : 'INT8'}</td>
          <td>{number(result[variant + '_size_mb'])}</td><td>{number(result[variant + '_perplexity'])}</td>
          <td>{number(timings?.average_latency_ms)}</td><td>{number(timings?.p95_latency_ms)}</td></tr>
      })}</tbody>
    </table></div>
    <Facts items={[['Speedup (×)', number(result.speedup)], ['Size reduction (%)', number(result.size_reduction_percent)],
      ['Token agreement', typeof result.token_agreement === 'number' ? pct(result.token_agreement) : '—'],
      ['Quantization (ms)', number(result.quantization_time_ms)]]} />
    <JsonDetails title="All benchmark measurements" value={result} />
  </>
}

export function Quantization() {
  const path = '/evaluate/quantization'
  const status = useQuery<{ unavailable_reason: string | null }>(path)
  const [result, setResult] = useState<Metrics>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function benchmark(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const runs = Number(new FormData(event.currentTarget).get('runs'))
    setBusy(true); setError(''); setResult(undefined)
    try { setResult(await post(path, { runs })) }
    catch (err) { setError((err as Error).message); status.refresh() }
    finally { setBusy(false) }
  }
  return <div className="equal-panels">
    <Card title="GPT-2 quantization">
      <p className="card-note">Compare the local checkpoint with an in-memory INT8 copy on CPU. Both use the same short benchmark text. The original weights stay unchanged and results are unsaved.</p>
      {status.error || !status.data ? <Pending error={status.error} retry={status.refresh} /> :
        status.data.unavailable_reason ? <Pending error={status.data.unavailable_reason} retry={status.refresh} /> :
          <form className="form-grid" onSubmit={benchmark}>
            <label>Timed runs per model<input name="runs" type="number" min="1" max="5" defaultValue="3" required disabled={busy} /></label>
            <button className="primary form-bottom" disabled={busy}>{busy ? 'Benchmarking…' : 'Run benchmark'}</button>
          </form>}
      {error && <ErrorNotice message={error} />}
      <a className="text-button" href="#/experiments">Browse saved experiments</a>
    </Card>
    <Card title="Original and quantized models">{result ? <QuantizationResults result={result} /> :
      <Pending empty={busy ? 'Benchmark running. This can take up to two minutes.' : 'Run the benchmark to compare size, latency and output quality.'} />}</Card>
  </div>
}
