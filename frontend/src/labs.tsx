import { useState, type FormEvent } from 'react'
import { ArrowRight, Plus } from 'lucide-react'
import { api, logout, post, submitJob, type Job, type Metrics, type Page, type User } from './api'
import { Badge, Card, ErrorNotice, Facts, JsonDetails, MetricList, PageHeader, Pending, number, shortId, time, useQuery } from './ui'
import { JobDetails } from './workspace'

const labels = (input: string) => {
  const parts = input.trim().split(/[\s,]+/)
  if (!input.trim() || parts.some(label => !/^-?\d+$/.test(label))) throw new Error('Enter comma-separated integer labels.')
  const values = parts.map(Number)
  if (values.some(value => !Number.isSafeInteger(value))) throw new Error('Labels must be safe integers.')
  return values
}
export { labels }

export function Evaluation({ user }: { user: User }) {
  const [mode, setMode] = useState('classification')
  const [result, setResult] = useState<Metrics>()
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function evaluate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError(''); setResult(undefined); setJob(undefined)
    const data = new FormData(event.currentTarget)
    try {
      if (mode === 'classification') {
        const y_true = labels(String(data.get('truth')))
        const y_pred = labels(String(data.get('prediction')))
        if (y_true.length !== y_pred.length) throw new Error('Actual and predicted arrays must have the same length.')
        setResult(await post('/evaluate', { model_name: String(data.get('model_name')), y_true, y_pred }))
      } else if (mode === 'rag') {
        setJob(await submitJob('rag_evaluation', Object.fromEntries(data)))
      } else if (mode === 'retrieval') {
        setResult(await post('/rag/query', { question: data.get('question'), top_k: Number(data.get('top_k')) }))
      } else {
        setResult(await post('/evaluate/optimization'))
      }
    } catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  return <><PageHeader title="Evaluation laboratory" description="Measure classification quality, retrieval and answer grounding, or the effect of a measured optimization." />
    <div className="equal-panels">
      <Card title="Evaluation configuration">
        {user.role === 'viewer' ? <Pending empty="An AI Engineer or administrator can run evaluations." /> :
          <form className="form-grid" onSubmit={evaluate}>
            <label className="wide">Evaluation<select value={mode} onChange={event => { setMode(event.target.value); setResult(undefined); setJob(undefined) }}>
              <option value="classification">Classification metrics</option><option value="rag">RAG answer quality and faithfulness</option>
              <option value="retrieval">Retrieval and generation</option><option value="optimization">Iris inference cache benchmark</option>
            </select></label>
            {mode === 'classification' && <>
              <label className="wide">Model name<input name="model_name" maxLength={100} required /></label>
              <label className="wide">Actual labels<textarea name="truth" rows={2} placeholder="0, 1, 2" required /></label>
              <label className="wide">Predicted labels<textarea name="prediction" rows={2} placeholder="0, 1, 1" required /></label>
            </>}
            {mode === 'rag' && <>
              <label className="wide">Question<input name="question" maxLength={2000} required /></label>
              <label className="wide">Candidate answer<textarea name="prediction" maxLength={8000} rows={2} required /></label>
              <label className="wide">Reference answer<textarea name="reference" maxLength={8000} rows={2} required /></label>
              <label className="wide">Retrieved context<textarea name="context" maxLength={16000} rows={4} required /></label>
            </>}
            {mode === 'retrieval' && <>
              <label className="wide">Question<input name="question" maxLength={2000} required /></label>
              <label>Top results<input type="number" name="top_k" min="1" max="10" defaultValue="4" required /></label>
              <p className="card-note wide">Uses the administrator-managed knowledge base and local Ollama model.</p>
            </>}
            {mode === 'optimization' && <p className="card-note wide">Measures the same Iris inference requests with and without the existing response cache.</p>}
            {error && <div className="wide"><ErrorNotice message={error} /></div>}
            <button disabled={busy} className="primary wide">{busy ? 'Running…' : 'Run evaluation'}</button>
          </form>}
      </Card>
      <Card title="Evaluation results">
        {result ? <>
          <MetricList data={result} fields={['accuracy', 'precision', 'recall', 'f1_score', 'total_samples', 'latency_ms',
            'retrieval_time', 'generation_time', 'total_time', 'speedup', 'cache_hits']} />
          {typeof result.answer === 'string' && <p className="card-note">{result.answer}</p>}
          <JsonDetails title="Measured result and source details" value={result} />
        </> : <Pending empty={job ? 'The RAG evaluation is running in the background.' : 'Run an evaluation to see its measurements.'} />}
      </Card>
    </div>
    {job && <JobDetails id={job.id} user={user} />}
  </>
}

type AgentRun = { id: string; engine: string; objective: string; status: string; duration_ms: number | null;
  created_at: string; accepted: boolean | null; report?: Metrics }
type Attempt = { id: string; tool_name: string; agent_role: string; status: string; attempt: number;
  duration_ms: number; error_type: string | null; security_details: Metrics }

export function Agents({ selected, user }: { selected?: string; user: User }) {
  const [error, setError] = useState('')
  const [submitted, setSubmitted] = useState<Job>()
  const [busy, setBusy] = useState(false)
  const runs = useQuery<Page<AgentRun>>('/agent-runs?limit=20', 9500)
  const path = selected ? '/agent-runs/' + selected : null
  const detail = useQuery<AgentRun>(path, 9500)
  const traces = useQuery<Page<Attempt>>(path && path + '/tool-executions?limit=100', 9500)
  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError('')
    const input = new FormData(event.currentTarget)
    try { setSubmitted(await submitJob('agent_execution', Object.fromEntries(input))); runs.refresh() }
    catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  return <><PageHeader title="AI agent laboratory" description="Execute the registered engineering team and inspect tool attempts, reviews, and security decisions." />
    <div className="equal-panels">
      <Card title="Execute engineering team">
        {user.role === 'viewer' ? <Pending empty="An AI Engineer or administrator can execute agents." /> :
          <form className="form-grid" onSubmit={run}>
            <label className="wide">Session name<input name="session" required maxLength={80} /></label>
            <label>Engine<select name="engine"><option value="python">Python</option><option value="langgraph">LangGraph</option></select></label>
            <label>Dataset<select name="dataset"><option>Iris</option></select></label>
            {error && <div className="wide"><ErrorNotice message={error} /></div>}
            <button disabled={busy} className="primary wide">{busy ? 'Submitting…' : 'Run agent team'}</button>
          </form>}
      </Card>
      <Card title="Agent execution history" action={<button className="text-button" onClick={runs.refresh}>Refresh</button>}>
        {runs.data ? runs.data.items.length ? <div className="catalog-list">
          {runs.data.items.map(run => <a key={run.id} href={'#/agents/' + run.id}>
            <span><strong>{run.engine} · {shortId(run.id)}</strong><small>{time(run.created_at)}</small></span>
            <Badge status={run.status} /><ArrowRight size={15} />
          </a>)}</div> : <Pending empty="No agent runs yet." /> : <Pending error={runs.error} retry={runs.refresh} />}
      </Card>
    </div>
    {submitted && <JobDetails id={submitted.id} user={user} />}
    {selected && <Card title="Agent run and tool traces">
      {detail.data ? <>
        <Facts items={[['Objective', detail.data.objective], ['Engine', detail.data.engine],
          ['Duration (ms)', number(detail.data.duration_ms)], ['Status', <Badge status={detail.data.status} />],
          ['Review', detail.data.accepted === null ? '—' : detail.data.accepted ? 'Accepted' : 'Rejected']]} />
        {detail.data.report && <JsonDetails title="Agent review and task outcomes" value={detail.data.report} />}
        {traces.data ? <div className="table-wrap"><table><thead><tr><th>Tool</th><th>Role</th><th>Status</th><th>Attempt</th><th>Duration (ms)</th><th>Security or error</th></tr></thead>
          <tbody>{traces.data.items.map(attempt => <tr key={attempt.id}><td>{attempt.tool_name}</td><td>{attempt.agent_role}</td>
            <td><Badge status={attempt.status} /></td><td>{attempt.attempt}</td><td>{number(attempt.duration_ms)}</td>
            <td>{String(attempt.security_details.category || attempt.error_type || '—')}</td></tr>)}</tbody></table></div>
          : <Pending error={traces.error} retry={traces.refresh} />}
      </> : <Pending error={detail.error} retry={detail.refresh} />}
    </Card>}
  </>
}

type ApiKey = { id: string; name: string; expires_at: string; revoked_at: string | null }

export function Account({ user }: { user: User }) {
  const keys = useQuery<ApiKey[]>('/auth/api-keys')
  const [generated, setGenerated] = useState('')
  const [error, setError] = useState('')
  async function create(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(''); setGenerated('')
    const input = new FormData(event.currentTarget)
    try {
      const result = await post<{ key: string }>('/auth/api-keys', { name: input.get('name'), expires_days: 30 })
      setGenerated(result.key); keys.refresh()
    } catch (error) { setError((error as Error).message) }
  }
  async function revoke(id: string) {
    try { await api('/auth/api-keys/' + id, { method: 'DELETE' }); keys.refresh(); setGenerated('') }
    catch (error) { setError((error as Error).message) }
  }
  async function changePassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError('')
    const input = new FormData(event.currentTarget)
    try {
      await post('/auth/password', Object.fromEntries(input))
      await logout()
    } catch (error) { setError((error as Error).message) }
  }
  return <><PageHeader title="Account" description="Review your account and manage API credentials." />
    <Card title="Profile"><Facts items={[['Email', user.email], ['Role', user.role], ['Account', user.active ? 'Active' : 'Disabled']]} /></Card>
    <Card title="Change password">
      <p className="card-note">Changing your password revokes existing sessions and API keys.</p>
      <form className="form-grid" onSubmit={changePassword}>
        <label>Current password<input type="password" name="current_password" autoComplete="current-password" minLength={12} maxLength={256} required /></label>
        <label>New password<input type="password" name="new_password" autoComplete="new-password" minLength={12} maxLength={256} required /></label>
        <button>Update password</button>
      </form>
    </Card>
    <Card title="API keys">
      <form className="form-grid" onSubmit={create}><label>Key name<input name="name" maxLength={80} required /></label>
        <button className="primary form-bottom"><Plus size={15} /> Create 30-day key</button></form>
      {error && <ErrorNotice message={error} />}
      {generated && <div className="key-value" role="status"><strong>Copy this key now. It is displayed once.</strong><code>{generated}</code>
        <button onClick={() => setGenerated('')}>Dismiss key</button></div>}
      {keys.data ? keys.data.length ? <div className="table-wrap"><table><thead><tr><th>Name</th><th>Expires</th><th>Status</th><th>Action</th></tr></thead>
        <tbody>{keys.data.map(key => <tr key={key.id}><td>{key.name}</td><td>{time(key.expires_at)}</td>
          <td><Badge status={key.revoked_at ? 'revoked' : new Date(key.expires_at) <= new Date() ? 'expired' : 'active'} /></td>
          <td>{!key.revoked_at && <button className="danger" onClick={() => void revoke(key.id)}>Revoke</button>}</td></tr>)}</tbody></table></div>
        : <Pending empty="No API keys yet." /> : <Pending error={keys.error} retry={keys.refresh} />}
    </Card></>
}

export function Admin({ user }: { user: User }) {
  const users = useQuery<User[]>('/admin/users')
  const audit = useQuery<{ id: string; action: string; actor_id: string | null; created_at: string }[]>('/admin/audit')
  const config = useQuery<Metrics>('/admin/configuration')
  const [error, setError] = useState('')
  async function update(record: User, role: User['role'], active: boolean) {
    setError('')
    try { await api('/admin/users/' + record.id, { method: 'PATCH', body: JSON.stringify({ role, active }) }); users.refresh(); audit.refresh() }
    catch (error) { setError((error as Error).message) }
  }
  async function registration(enabled: boolean) {
    setError('')
    try {
      await api('/admin/configuration', { method: 'PATCH', body: JSON.stringify({ registration_enabled: enabled }) })
      config.refresh(); audit.refresh()
    } catch (error) { setError((error as Error).message) }
  }
  return <><PageHeader title="Administration" description="Manage account access and inspect security audit events." />
    {error && <ErrorNotice message={error} />}
    <Card title="User access">{users.data ?
      <div className="table-wrap"><table><thead><tr><th>Account</th><th>Role</th><th>Access</th></tr></thead>
        <tbody>{users.data.map(record => <tr key={record.id}><td>{record.email}</td>
          <td><select aria-label={'Role for ' + record.email} value={record.role} disabled={record.id === user.id}
            onChange={event => void update(record, event.target.value as User['role'], record.active)}>
            <option>viewer</option><option>engineer</option><option>admin</option></select></td>
          <td><button disabled={record.id === user.id} onClick={() => void update(record, record.role, !record.active)}>
            {record.active ? 'Disable' : 'Enable'}</button></td></tr>)}</tbody></table></div>
      : <Pending error={users.error} retry={users.refresh} />}</Card>
    <Card title="Security configuration">{config.data ? <>
      <Facts items={Object.entries(config.data).map(([key, value]) => [key.replaceAll('_', ' '), String(value)])} />
      <button onClick={() => void registration(!config.data?.registration_enabled)}>
        {config.data.registration_enabled ? 'Disable public registration' : 'Enable public registration'}
      </button></> : <Pending error={config.error} retry={config.refresh} />}</Card>
    <Card title="Security audit">{audit.data ? <div className="table-wrap"><table><thead><tr><th>Event</th><th>Actor</th><th>Time</th></tr></thead>
      <tbody>{audit.data.map(item => <tr key={item.id}><td>{item.action}</td><td>{item.actor_id ? shortId(item.actor_id) : '—'}</td>
        <td>{time(item.created_at)}</td></tr>)}</tbody></table></div> : <Pending error={audit.error} retry={audit.refresh} />}</Card>
  </>
}
