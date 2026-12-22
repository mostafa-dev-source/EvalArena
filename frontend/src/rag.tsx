import { useState, type FormEvent } from 'react'
import { post, submitJob, type Job, type Metrics, type User } from './api'
import { Badge, Card, ErrorNotice, Facts, JobOptions, JsonDetails, Pending, number, titleCase, useQuery } from './ui'
import { RetrievalMetrics } from './benchmarks'
import { EvaluationScores } from './measurements'
import { JobDetails } from './workspace'

type Knowledge = {
  generator_model: string; embedding_model: string; indexed: boolean; total_chunks: number; distance_metric: string
}
type Source = { reference: string; id: string; source: string; score: number }
export type Answer = {
  question: string; answer: string; status: 'Generated' | 'No Evidence'; sources: Source[]
  citation_status: string | null; cited_sources: number[]; retrieved_count: number | null
  quarantined_count: number; omitted_for_budget: number; retrieval_time: number; generation_time: number; total_time: number
}

export function KnowledgeBase({ user }: { user: User }) {
  const info = useQuery<Knowledge>('/rag/info')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function index(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const data = new FormData(form)
    const chunk_size = Number(data.get('chunk_size')), overlap = Number(data.get('overlap'))
    setMessage(''); setError('')
    if (overlap >= chunk_size) { setError('Overlap must be smaller than the chunk size.'); return }
    setBusy(true)
    try {
      const result = await post<{ total_chunks: number; total_documents: number }>('/rag/index', { chunk_size, overlap })
      setMessage('Indexed ' + number(result.total_chunks) + ' chunks from ' + number(result.total_documents) + ' documents.')
      form.reset()
      info.refresh()
    } catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  const kb = info.data
  return <Card title="Knowledge base" action={<button className="text-button" onClick={info.refresh}>Refresh</button>}>
    {kb && !info.error ? <Facts items={[
      ['Index', kb.indexed ? 'Indexed' : 'Empty'], ['Chunks', number(kb.total_chunks)],
      ['Generator', kb.generator_model], ['Embedding model', kb.embedding_model], ['Distance', kb.distance_metric],
    ]} /> : <Pending error={info.error} retry={info.refresh} />}
    {user.role === 'admin' && kb && !info.error && <details className="job-options">
      <summary>Manage document index</summary>
      <form className="form-grid" onSubmit={index}>
        <label>Chunk size<input type="number" name="chunk_size" min="20" max="500" defaultValue="100" required /></label>
        <label>Overlap<input type="number" name="overlap" min="0" max="100" defaultValue="20" required /></label>
        <label className="wide confirm"><input type="checkbox" required />Replace the shared index with documents from the server.</label>
        <button className="danger" disabled={busy}>{busy ? 'Indexing…' : 'Index documents'}</button>
      </form>
      {error && <ErrorNotice message={error} />}
      {message && <p role="status">{message}</p>}
    </details>}
  </Card>
}

export function AnswerReview({ user, question = '', prediction = '' }: {
  user: User; question?: string; prediction?: string
}) {
  const [execution, setExecution] = useState('direct')
  const background = execution === 'job'
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [job, setJob] = useState<Job>()
  const [result, setResult] = useState<Metrics>()
  const [query, setQuery] = useState(question)
  const [candidate, setCandidate] = useState(prediction)
  if (user.role === 'viewer') return null
  async function evaluate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const payload = { question: query, prediction: candidate, reference: data.get('reference'), context: data.get('context') }
    setError(''); setBusy(true); setJob(undefined); setResult(undefined)
    try {
      if (background) setJob(await submitJob('rag_evaluation', payload, Number(data.get('priority')), Number(data.get('max_retries'))))
      else setResult(await post<Metrics>('/rag/evaluate', { ...payload, persist: execution === 'save' }))
    } catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  return <>
    <div className="equal-panels">
      <Card title="Answer and evidence">
        <p className="card-note">Compare a model response with a reference and its supporting evidence.</p>
        <form className="form-grid" onSubmit={evaluate}>
          <label className="wide">Question<textarea name="question" rows={2} value={query} onChange={e => setQuery(e.target.value)} maxLength={2000} required /></label>
          <label className="wide">Candidate answer<textarea name="prediction" value={candidate} onChange={e => setCandidate(e.target.value)} maxLength={8000} rows={3} required /></label>
          <label className="wide">Reference answer<textarea name="reference" maxLength={8000} rows={2} required /></label>
          <label className="wide">Retrieved context<textarea name="context" maxLength={16000} rows={4} required /></label>
          <label className="wide">Execution<select value={execution} disabled={busy} onChange={e => setExecution(e.target.value)}>
            <option value="direct">Evaluate now · unsaved</option>
            <option value="save">Evaluate now · save experiment</option>
            <option value="job">Background job · worker protocol</option>
          </select></label>
          {background && <><p className="card-note wide">Job inputs, including the answer and evidence, are stored. Claim verification needs a supporting worker protocol, the NLI model and Ollama.</p><JobOptions /></>}
          {!background && <p className="card-note wide">Direct evaluations use the legacy judge for answer scores. Choose a configured background worker for individual claim verdicts.</p>}
          {query.length > 2000 && <p className="wide" role="alert">Shorten the question to 2,000 characters for evaluation.</p>}
          {candidate.length > 8000 && <p className="wide" role="alert">Shorten the answer to 8,000 characters for evaluation.</p>}
          {error && <div className="wide"><ErrorNotice message={error} /></div>}
          <button className="primary wide" disabled={busy || query.length > 2000 || candidate.length > 8000}>{busy ? 'Running…' : 'Run evaluation'}</button>
        </form>
      </Card>
      {job ? <JobDetails key={job.id} id={job.id} user={user} /> :
        <Card title="Evaluation results">{result ? <>
          <EvaluationScores result={result} /><JsonDetails title="Measured result and source details" value={result} />
        </> : <Pending empty={busy ? undefined : 'Provide a reference answer and the evidence used to answer the question.'} />}</Card>}
    </div>
  </>
}

export function Retrieval({ user, lab = false }: { user: User; lab?: boolean }) {
  const [answer, setAnswer] = useState<Answer>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [cutoff, setCutoff] = useState(3)
  const [ranking, setRanking] = useState(false)
  const [review, setReview] = useState(false)
  async function retrieve(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setBusy(true); setError(''); setAnswer(undefined); setReview(false); setRanking(false)
    setCutoff(Number(form.get('top_k')))
    try {
      setAnswer(await post<Answer>('/rag/query', {
        question: form.get('question'), top_k: Number(form.get('top_k')), min_score: Number(form.get('min_score')),
      }))
    } catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  return <>
    <KnowledgeBase user={user} />
    {user.role !== 'viewer' && <div className="equal-panels">
      <Card title="Retrieval and generation">
        <form className="form-grid" onSubmit={retrieve}>
          <label className="wide">Question<textarea name="question" maxLength={2000} rows={5} required /></label>
          <label>Top results<input name="top_k" type="number" min="1" max="10" defaultValue={lab ? 4 : 3} required /></label>
          <label>Minimum score<input name="min_score" type="number" min="-1" max="1" step="any" defaultValue="0.3" required /></label>
          {error && <div className="wide"><ErrorNotice message={error} /></div>}
          <button className="primary wide" disabled={busy}>{busy ? 'Retrieving…' : lab ? 'Run evaluation' : 'Ask knowledge base'}</button>
        </form>
      </Card>
      <Card title={lab ? 'Evaluation results' : 'Grounded answer'}>
        {answer ? <>
          <div className="detail-heading"><Badge status={answer.status} />
            {answer.citation_status && <span>Citations · {titleCase(answer.citation_status)}</span>}</div>
          <p className="response-text">{answer.answer}</p>
          <Facts items={[['Retrieval (s)', number(answer.retrieval_time, 4)], ['Generation (s)', answer.status === 'Generated' ? number(answer.generation_time, 4) : '—'],
            ['Total (s)', number(answer.total_time, 4)], ['Retrieved', number(answer.retrieved_count)],
            ['Quarantined', number(answer.quarantined_count)], ['Over budget', number(answer.omitted_for_budget)]]} />
          {answer.sources.map((source, i) => <div className="source-line" key={source.id}>
            <span>{source.reference} · {source.source} · <code>{source.id}</code>{answer.cited_sources.includes(i + 1) && ' · Cited'}</span>
            <code>{number(source.score, 4)}</code>
          </div>)}
          <JsonDetails title="Measured result and source details" value={answer} />
          <div className="inline-actions">
            <button aria-expanded={ranking} onClick={() => setRanking(!ranking)}>{ranking ? 'Close ranking' : 'Evaluate retrieval'}</button>
            {answer.status === 'Generated' && <button aria-expanded={review} onClick={() => setReview(!review)}>
            {review ? 'Close evaluation' : 'Evaluate response'}</button>}
          </div>
        </> : <Pending empty={busy ? undefined : 'Answers, source references and similarity scores will appear here.'} />}
      </Card>
    </div>}
    {ranking && answer && <RetrievalMetrics ranked={answer.sources.map(source => source.id)} cutoff={cutoff} />}
    {review && answer && <p className="card-note">Enter the original evidence below. The retrieval API returns source references and scores without passage text.</p>}
    {review && answer && <AnswerReview user={user} question={answer.question} prediction={answer.answer} />}
  </>
}
