import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ArrowRight, Copy, GitCompareArrows, Library, Play, SquareTerminal } from 'lucide-react'
import { api, type User } from './api'
import { Card, ErrorNotice, Facts, PageHeader, Pending, number, useQuery } from './ui'
import { AnswerReview, Retrieval } from './rag'

type AvailableModel = {
  id: string; name: string; provider: 'local' | 'ollama'; parameter_size: string | null; size_bytes: number | null
}
type ModelCatalog = { models: AvailableModel[] }
type ModelInfo = {
  model_name: string; device: string; model_type: string; parameters: number; parameter_memory_mb: number
  vocab_size: number; num_layers: number; num_heads: number; embedding_dim: number; max_sequence_length: number | null
}
type Completion = {
  prompt: string; model_name: string; generated_text: string; full_text: string; strategy: string
  input_tokens: number | null; generated_tokens: number | null; total_tokens: number | null
  generation_time: number; tokens_per_second: number | null
}
const modes = [['generate', 'Generate', SquareTerminal], ['compare', 'Compare models', GitCompareArrows],
  ['rag', 'RAG Studio', Library]] as const
const strategies = { greedy: 'Greedy', temperature: 'Temperature', top_k: 'Top-K', top_p: 'Top-P' }
type Strategy = keyof typeof strategies

function ModelSelect({ label, models, value, onChange, disabled }: {
  label: string; models: AvailableModel[]; value: string; onChange: (value: string) => void; disabled: boolean
}) {
  return <label>{label}<select aria-label={label} value={value} disabled={disabled || models.length === 0}
    onChange={event => onChange(event.target.value)}>
    {models.map(model => <option value={model.id} key={model.id}>
      {model.name} · {model.provider === 'local' ? 'Local' : 'Ollama'}
    </option>)}
  </select></label>
}

function Settings({ slot, compare, disabled }: { disabled: boolean; slot: 'A' | 'B'; compare: boolean }) {
  const [strategy, setStrategy] = useState<Strategy>(slot === 'A' ? 'greedy' : 'top_p')
  return <fieldset disabled={disabled} className="form-grid sampling">
    <legend>{compare ? 'Configuration ' + slot : 'Generation settings'}</legend>
    <label>Strategy<select name={slot + 'strategy'} value={strategy} onChange={event => setStrategy(event.target.value as Strategy)}>
      {Object.entries(strategies).map(([id, label]) => <option value={id} key={id}>{label}</option>)}
    </select></label>
    <label>Max new tokens<input type="number" name={slot + 'max_new_tokens'} min="1" max="256" defaultValue="50" required /></label>
    {strategy !== 'greedy' && <>
      <label>Temperature<input type="number" name={slot + 'temperature'} min="0" max="2" step="any" defaultValue="1" required /></label>
      <label>Seed<input name={slot + 'seed'} type="number" min="0" max="4294967295" placeholder="Optional" /></label>
      {strategy === 'top_k' && <label>Top-K<input type="number" name={slot + 'top_k'} min="1" max="1000" defaultValue="50" required /></label>}
      {strategy === 'top_p' && <label>Top-P<input type="number" name={slot + 'top_p'} min="0" max="1" step="any" defaultValue="0.9" required /></label>}
    </>}
  </fieldset>
}

function configuration(form: FormData, slot: string) {
  const parameters: Record<string, number> = {}
  for (const field of ['temperature', 'top_k', 'top_p', 'max_new_tokens', 'seed']) {
    const value = form.get(slot + field)
    if (value !== null && value !== '') parameters[field] = Number(value)
  }
  if (parameters.temperature === 0 || parameters.top_p === 0) throw Error('Temperature and Top-P must be greater than zero.')
  return { prompt: String(form.get('prompt')), strategy: form.get(slot + 'strategy') as Strategy, ...parameters }
}
type Run = { requestSeconds: number; ollama: boolean; data: Completion; config: ReturnType<typeof configuration> }

function Output({ run, review, onReview }: { run: Run; review: boolean; onReview: () => void }) {
  const [full, setFull] = useState(false)
  const [status, setStatus] = useState('')
  const { data, config } = run
  const text = full ? data.full_text : data.generated_text
  async function copy() {
    try { await navigator.clipboard.writeText(text); setStatus('Copied') }
    catch { setStatus('Select and copy the text manually.') }
  }
  return <>
    <div className="detail-heading"><strong>{data.model_name}</strong>
      <span className="muted">{strategies[config.strategy]}</span>
      <button className="text-button" aria-pressed={full} onClick={() => { setFull(!full); setStatus('') }}>
        {full ? 'Continuation only' : 'Include prompt'}
      </button>
    </div>
    <div className="response-text">{text || 'No visible continuation returned.'}</div>
    <Facts items={[[run.ollama ? 'Ollama total (s)' : 'Generation (s)', number(data.generation_time, 4)],
      ['End-to-end request (s)', number(run.requestSeconds, 4)], ['Tokens / second', number(data.tokens_per_second, 2)],
      ['Input tokens', number(data.input_tokens)], ['Generated tokens', number(data.generated_tokens)], ['Total tokens', number(data.total_tokens)]]} />
    {run.ollama && <p className="card-note">Ollama time includes model loading and prompt processing. The API uses elapsed model request time if Ollama omits its total.</p>}
    <details className="json"><summary>Submitted prompt and settings</summary><pre>{JSON.stringify(config, null, 2)}</pre></details>
    <div className="inline-actions">
      <button onClick={() => void copy()} disabled={!text}><Copy size={15} /> Copy</button>
      <button onClick={onReview} aria-expanded={review} disabled={!data.generated_text.trim()}>
        {review ? 'Close evaluation' : 'Evaluate response'} <ArrowRight size={15} />
      </button>
      <span role="status">{status}</span>
    </div>
  </>
}

export function Playground({ user }: { user: User }) {
  const [mode, setMode] = useState<typeof modes[number][0]>('generate')
  const [prompt, setPrompt] = useState('')
  const [inspect, setInspect] = useState(false)
  const [runs, setRuns] = useState<Run[]>([])
  const [review, setReview] = useState<number>()
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [modelA, setModelA] = useState('')
  const [modelB, setModelB] = useState('')
  const pending = useRef<AbortController | null>(null)
  const catalog = useQuery<ModelCatalog>('/llm/models')
  const selectedModel = catalog.data?.models.find(model => model.id === modelA)
  const model = useQuery<ModelInfo>(inspect && selectedModel?.provider === 'local' ? '/llm/info' : null)
  const compare = mode === 'compare'
  const active = review == null ? undefined : runs[review]?.data
  const info = model.data
  useEffect(() => () => pending.current?.abort(), [])
  useEffect(() => {
    if (!catalog.data) return
    const ids = catalog.data.models.map(item => item.id)
    if (!ids.includes(modelA)) setModelA(ids[0] ?? '')
    if (!ids.includes(modelB)) setModelB(ids[1] ?? ids[0] ?? '')
  }, [catalog.data, modelA, modelB])

  async function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (pending.current || user.role === 'viewer') return
    const controller = new AbortController()
    pending.current = controller
    setError(''); setRuns([]); setReview(undefined)
    try {
      const form = new FormData(event.currentTarget)
      const selected = compare ? [modelA, modelB] : [modelA]
      if (selected.some(id => !id)) throw Error('Select an available model before generating.')
      const requests = selected.map((id, index) => {
        const model = catalog.data?.models.find(item => item.id === id)
        if (!model) throw Error('That model is no longer available. Refresh the model list.')
        const config = configuration(form, compare ? (index === 0 ? 'A' : 'B') : 'A')
        return { model, config }
      })
      for (const [index, { model, config }] of requests.entries()) {
        if (controller.signal.aborted) return
        setBusy(compare ? 'Running ' + (index + 1) + ' of 2…' : 'Generating…')
        const path = model.provider === 'ollama' ? '/llm/ollama/generate' : '/llm/generate'
        const body = model.provider === 'ollama' ? { ...config, model_name: model.id } : config
        const start = performance.now()
        const data = await api<Completion>(path, {
          method: 'POST', body: JSON.stringify(body), signal: controller.signal,
        })
        const requestSeconds = (performance.now() - start) / 1000
        setRuns(previous => [...previous, { data, config, requestSeconds, ollama: model.provider === 'ollama' }])
      }
    } catch (error) {
      if (!controller.signal.aborted) setError((error as Error).message)
    } finally { pending.current = null; setBusy('') }
  }

  return <>
    <PageHeader title="LLM Playground" description="Generate text with installed models, compare responses, or ask the knowledge base." />
    <div className="mode-switch" role="group" aria-label="Playground mode">
      {modes.map(([id, title, Icon]) => <button key={id} disabled={!!busy} aria-pressed={mode === id}
        onClick={() => { if (id !== mode) { setMode(id); setReview(undefined); setRuns([]); setError('') } }}>
        <Icon size={16} />{title}
      </button>)}
    </div>
    {mode === 'rag' ? <Retrieval user={user} /> : <>
      <div className="play-layout">
        <div>
          <Card title={compare ? 'Shared prompt' : 'Prompt'} action={<span className="muted">{number(prompt.length)} / 4,000</span>}>
            {user.role === 'viewer' ? <Pending empty="An engineer or administrator can generate text." /> :
              <form id="generation" onSubmit={generate}>
                <textarea aria-label="Prompt" placeholder="Write the opening text you want the model to continue…" rows={6}
                  name="prompt" maxLength={4000} required value={prompt} disabled={!!busy} onChange={event => setPrompt(event.target.value)} />
                <div className={compare ? 'comparison' : ''}>
                  <ModelSelect label={compare ? 'Model A' : 'Model'} models={catalog.data?.models ?? []} value={modelA}
                    onChange={setModelA} disabled={!!busy} />
                  {compare && <ModelSelect label="Model B" models={catalog.data?.models ?? []} value={modelB}
                    onChange={setModelB} disabled={!!busy} />}
                </div>
                <div className={compare ? 'comparison' : ''}>
                  <Settings disabled={!!busy} slot="A" compare={compare} />
                  {compare && <Settings disabled={!!busy} slot="B" compare />}
                </div>
                {error && <ErrorNotice message={error} />}
                <div className="inline-actions">
                  <button className="primary" disabled={!prompt.trim() || !modelA || (compare && !modelB) || !!busy}>
                    <Play size={15} />
                    {busy || (compare ? 'Compare models' : 'Generate response')}</button>
                  {compare && <small className="muted">This comparison sends one request at a time.</small>}
                </div>
              </form>}
          </Card>
        </div>
        <Card title="Available models" action={<button className="text-button" disabled={!!busy} onClick={catalog.refresh}>Refresh</button>}>
          {catalog.error ? <Pending error={catalog.error} retry={catalog.refresh} /> :
            !catalog.data ? <Pending /> : <>
              <div role="status">
                <Facts items={[
                  ['Local GPT-2', catalog.data.models.some(item => item.provider === 'local') ? 'Available' : 'Unavailable'],
                  ['Ollama', catalog.data.models.some(item => item.provider === 'ollama') ? 'Available' : 'No models available'],
                ]} />
              </div>
              <p className="card-note">Only generation models are listed. Refresh to check again.</p>
              <div className="catalog-list">{catalog.data.models.map(item => <div key={item.id}>
                <span><strong>{item.name}</strong><small>{item.provider === 'local' ? 'Local checkpoint' : 'Ollama'}{item.parameter_size ? ' · ' + item.parameter_size : ''}</small></span>
              </div>)}</div>
            </>}
          {selectedModel?.provider === 'local' && (!inspect ? <button disabled={!!busy} onClick={() => setInspect(true)}>Load GPT-2 details</button> :
            info ? <><strong>{info.model_name}</strong><Facts items={[
              ['Architecture', info.model_type], ['Device', info.device], ['Context (tokens)', number(info.max_sequence_length)],
              ['Parameters', number(info.parameters)], ['Weights (MiB)', number(info.parameter_memory_mb, 1)],
              ['Vocabulary', number(info.vocab_size)], ['Layers', number(info.num_layers)], ['Heads', number(info.num_heads)],
              ['Embedding size', number(info.embedding_dim)],
            ]} /></> : <Pending error={model.error} retry={model.refresh} />)}
        </Card>
      </div>
      <div className={compare ? 'equal-panels' : ''}>
        {(compare ? ['Response A', 'Response B'] : ['Response']).map((title, index) =>
          <Card key={title} title={title}>
            {runs[index] ? <Output run={runs[index]} review={review === index}
              onReview={() => setReview(review === index ? undefined : index)} /> :
              <Pending empty={busy || (error ? 'No response received.' : 'Run the prompt to see the continuation and token measurements.')} />}
          </Card>)}
      </div>
      {active && <AnswerReview key={review} user={user} question={active.prompt} prediction={active.generated_text} />}
    </>}
  </>
}
