import { useState, type FormEvent } from 'react'
import { ArrowRight, Cpu, Database, Layers3, Plus, Server, Zap } from 'lucide-react'
import { JobDistribution, QuickActions, Totals, type Summary } from './overview'
import { post, submitJob, type Experiment, type Job, type JobPage, type JobType, type Metrics, type Page, type System, type User } from './api'
import { Badge, Card, ErrorNotice, Facts, JobOptions, JobTable, JsonDetails, LossChart, MetricList, More, PageHeader, Pending, Progress, canCancel, names, number, pct, shortId, time, titleCase, useQuery } from './ui'
import { AgentReview, BenchmarkTable, EvaluationScores, TrainingResults, VariantTable, experimentProtocol, type Benchmark, type Measurement } from './measurements'

type CatalogItem = { id: string; name: string; framework?: string; task_type?: string; description?: string | null }
type Version = { id: string; version: string; configuration: Metrics; parameter_count?: number; checksum?: string; total_samples?: number }
type ExperimentPage = { experiments: Experiment[]; total: number }
const terminal = ['completed', 'failed', 'cancelled']
const jobStatuses = ['pending', 'queued', 'running', 'retrying', ...terminal]

export function Overview({ user }: { user: User }) {
  const summary = useQuery<Summary>('/platform/overview', 8000)
  const jobs = useQuery<JobPage>('/jobs?limit=5', 3000)
  const experiments = useQuery<ExperimentPage>('/experiments?limit=5', 12000)
  const status = useQuery<System>('/platform/status', 15000)
  const snapshot = summary.error ? undefined : summary.data
  return <div className="overview">
    <PageHeader title="Workspace overview" description="Track training jobs, experiment results, and system health."
      action={user.role !== 'viewer' && <a className="button primary" href="#/training"><Plus size={17} /> New training job</a>} />
    {summary.error && <ErrorNotice message={summary.error} retry={summary.refresh} />}
    <Totals summary={snapshot} />
    <div className="overview-panels">
      <div className="activity">
        <Card title="Job activity" action={<a className="text-button" href="#/jobs">Job center <ArrowRight size={15} /></a>}>
          {jobs.data && !jobs.error ? <JobTable jobs={jobs.data.items} /> : <Pending error={jobs.error} retry={jobs.refresh} />}
        </Card>
      </div>
      <Card title="Job distribution">
        {snapshot ? <JobDistribution summary={snapshot} /> : <Pending empty={summary.error ? 'Job counts unavailable.' : undefined} />}
      </Card>
      <Card title="System health" action={<a className="text-button" href="#/monitoring">Details <ArrowRight size={15} /></a>}>
        {status.data && !status.error ? <ServiceFacts system={status.data} /> : <Pending error={status.error} retry={status.refresh} />}
      </Card>
      <div className="recent">
        <Card title="Recent experiments" action={<a className="text-button" href="#/experiments">All experiments <ArrowRight size={15} /></a>}>
          {experiments.data && !experiments.error ? <ExperimentTable rows={experiments.data.experiments} overview /> :
            <Pending error={experiments.error} retry={experiments.refresh} />}
          {snapshot && <p className="card-note">{number(snapshot.counts.evaluations, 0)} stored evaluation measurements</p>}
        </Card>
      </div>
      <QuickActions user={user} />
    </div>
  </div>
}

function ServiceFacts({ system }: { system: System }) {
  const services = [['api', 'FastAPI', Server], ['postgresql', 'PostgreSQL', Database], ['redis', 'Redis', Zap]] as const
  return <div className="service-list">
    {services.map(([key, label, Icon]) => <div key={key}>
      <span><Icon size={16} />{label}</span>
      <Badge status={system[key] == null ? 'unknown' : system[key] ? 'available' : 'unavailable'} /></div>)}
    <div><span><Cpu size={16} />Celery workers</span>
      {system.workers === 0 ? <Badge status="no_response" /> :
        <strong>{system.workers == null ? 'Unknown' : number(system.workers, 0)}</strong>}</div>
    <div><span><Layers3 size={16} />Broker queue depth</span>
      <strong>{system.queue_depth == null ? 'Unknown' : number(system.queue_depth, 0)}</strong></div>
  </div>
}

export function Monitoring() {
  const status = useQuery<System & { requests?: number; error_rate?: number; request_latency_ms?: number }>(
    '/platform/dashboard-status', 12000,
  )
  const report = useQuery<{ job_durations: Record<string, number>; retries: number; cancellations: number; failure_rate: number }>(
    '/platform/metrics-summary', 12000,
  )
  return <><PageHeader title="System monitoring" description="Availability, queue activity, and measured execution times." />
    <div className="equal-panels">
      <Card title="Service availability">{status.data && !status.error ? <ServiceFacts system={status.data} /> :
        <Pending error={status.error} retry={status.refresh} />}</Card>
      <Card title="API activity">{status.data && !status.error ? <Facts items={[
        ['Requests', number(status.data.requests, 0)], ['HTTP error rate', pct(status.data.error_rate)],
        ['Mean latency (ms)', number(status.data.request_latency_ms)],
      ]} /> : <Pending error={status.error} retry={status.refresh} />}</Card>
      <Card title="Job outcomes">{report.data && !report.error ? <Facts items={[
        ['Failures', pct(report.data.failure_rate)], ['Retries', number(report.data.retries, 0)],
        ['Cancellations', number(report.data.cancellations, 0)],
      ]} /> : <Pending error={report.error} retry={report.refresh} />}</Card>
      <Card title="Mean completed job duration">
        {report.data && !report.error ? Object.keys(report.data.job_durations).length ? <Facts items={Object.entries(report.data.job_durations).map(([key, value]) =>
          [names[key] || key, number(value) + ' s'])} /> : <Pending empty="No completed job durations yet." /> : <Pending error={report.error} retry={report.refresh} />}
      </Card>
    </div></>
}

export function Jobs({ selected, user }: { selected?: string; user: User }) {
  const [status, setStatus] = useState('')
  const [type, setType] = useState('')
  const [offset, setOffset] = useState(0)
  const params = new URLSearchParams({ offset: String(offset), limit: '20' })
  if (status) params.set('status', status)
  if (type) params.set('job_type', type)
  const jobs = useQuery<JobPage>('/jobs?' + params, 3000)
  return <><PageHeader title="Job center" description="Track queued submissions, live progress, and stored results."
    action={user.role !== 'viewer' && <a className="button primary" href="#/training"><Plus size={16} /> New training job</a>} />
    <Card title="Background jobs">
      <div className="filter-bar">
        <label>Status<select value={status} onChange={event => { setStatus(event.target.value); setOffset(0) }}>
          <option value="">All statuses</option>{jobStatuses.map(value => <option key={value}>{value}</option>)}
        </select></label>
        <label>Workload<select value={type} onChange={event => { setType(event.target.value); setOffset(0) }}>
          <option value="">All workloads</option>{Object.entries(names).map(([value, name]) => <option value={value} key={value}>{name}</option>)}
        </select></label>
      </div>
      {jobs.data && !jobs.error ? <><JobTable jobs={jobs.data.items} /><More offset={offset} hasMore={jobs.data.has_more} move={setOffset} /></> :
        <Pending error={jobs.error} retry={jobs.refresh} />}
    </Card>
    {selected && <JobDetails key={selected} id={selected} user={user} />}
  </>
}

export function JobDetails({ id, user }: { id: string; user: User }) {
  const job = useQuery<Job>('/jobs/' + id, 2300)
  const result = useQuery<{ result: Metrics }>(job.data?.status === 'completed' ? '/jobs/' + id + '/result' : null)
  const [failure, setFailure] = useState('')
  const [busy, setBusy] = useState(false)
  async function cancel() {
    setBusy(true); setFailure('')
    try { await post('/jobs/' + id + '/cancel'); job.refresh() }
    catch (error) { setFailure((error as Error).message) }
    finally { setBusy(false) }
  }
  const record = job.data
  return <Card title="Job details" action={record && canCancel(record) && user.role !== 'viewer'
    ? <button className="danger" disabled={busy} onClick={() => void cancel()}>Request cancellation</button> : undefined}>
    {failure && <ErrorNotice message={failure} />}
    {!record || job.error ? <Pending error={job.error} retry={job.refresh} /> : <>
      <div className="detail-heading"><strong>{names[record.job_type]}</strong><Badge status={record.status} /></div>
      <Progress value={record.progress} />
      <Facts items={[['Identifier', <code>{record.id}</code>], ['Attempts', record.attempt_count],
        ['Priority', record.priority], ['Maximum retries', record.max_retries],
        ['Created', time(record.created_at)], ['Queued', time(record.queued_at)], ['Started', time(record.started_at)],
        ['Last heartbeat', time(record.heartbeat_at)], ['Finished', time(record.finished_at)]]} />
      {record.cancellation_requested && record.status === 'running' && <p className="card-note" role="status">Waiting for a safe cancellation point.</p>}
      {record.error_message && <ErrorNotice message={record.error_message} />}
      {record.experiment_id && <a className="text-button" href={'#/experiments/' + record.experiment_id}>View experiment <ArrowRight size={15} /></a>}
      {record.agent_run_id && <a className="text-button" href={'#/agents/' + record.agent_run_id}>View agent run <ArrowRight size={15} /></a>}
      {result.error && <ErrorNotice message={result.error} retry={result.refresh} />}
      {result.data && <JobResult result={result.data.result} />}
    </>}
  </Card>
}

export { evaluationStateNotice } from './measurements'

function JobResult({ result }: { result: Metrics }) {
  const history = typeof result.history === 'object' && result.history !== null ? result.history as Metrics : {}
  return <>
    {result.evaluation_state != null ? <EvaluationScores result={result} /> : <MetricList data={result} fields={['training_accuracy', 'validation_accuracy', 'testing_accuracy', 'epochs_trained',
      'best_val_loss', 'overfitting_gap', 'training_time', 'training_seconds', 'loss_improvement']} />}
    <AgentReview review={result.review} />
    <TrainingResults result={result} />
    <LossChart training={result.train_loss || history.train_loss} validation={result.val_loss || history.validation_loss} />
    <JsonDetails title="Full job result" value={result} />
  </>
}

export function Training({ user }: { user: User }) {
  const [neural, setNeural] = useState('RegularizedIrisNetwork')
  const [kind, setKind] = useState<JobType>('neural_training')
  const [submitted, setSubmitted] = useState<Job>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function train(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(''); setBusy(true)
    const form = new FormData(event.currentTarget)
    const configuration: Metrics = {}
    for (const key of ['model_name', 'dataset']) {
      const value = form.get(key); if (value) configuration[key] = value
    }
    for (const key of ['epochs', 'learning_rate', 'patience', 'weight_decay', 'hidden_size', 'dropout_rate', 'batch_size', 'num_layers', 'max_length', 'seed']) {
      const value = form.get(key); if (value) configuration[key] = Number(value)
    }
    try { setSubmitted(await submitJob(kind, configuration, Number(form.get('priority')), Number(form.get('max_retries')))) }
    catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  const history = useQuery<JobPage>('/jobs?limit=6&job_type=' + kind, 3500)
  return <><PageHeader title="Training laboratory" description="Configure a model, run training in the background, and inspect measured results." />
    <div className="equal-panels">
      <Card title="Training configuration">
        {user.role === 'viewer' ? <Pending empty="An AI Engineer or administrator can submit a training job." /> :
          <form className="form-grid" onSubmit={train}>
            <label className="wide">Workload<select value={kind} onChange={event => { setKind(event.target.value as JobType); setError('') }}>
              <option value="neural_training">Neural network</option><option value="classical_training">Classical ML</option>
              <option value="llm_fine_tuning">LLM fine-tuning</option>
            </select></label>
            {kind === 'llm_fine_tuning' ? <p className="wide card-note">Uses the server’s local GPT-2 checkpoint and training dataset.</p> :
              <><label>Model<select key={kind} name="model_name"
                defaultValue={kind === 'neural_training' ? neural : 'LogisticRegression'}
                onChange={event => { if (kind === 'neural_training') setNeural(event.target.value) }}>
                {(kind === 'neural_training' ? ['RegularizedIrisNetwork', 'IrisNeuralNetwork'] :
                  ['LogisticRegression', 'DecisionTree', 'RandomForest']).map(model => <option key={model}>{model}</option>)}
              </select></label><label>Dataset<select name={kind === 'neural_training' ? 'dataset' : undefined}><option>Iris</option></select></label></>}
            {kind !== 'classical_training' && <>
              <label>Epochs<input key={kind + '-epochs'} name="epochs" type="number" min="1" max={kind === 'neural_training' ? 300 : 5}
                defaultValue={kind === 'neural_training' ? 40 : 1} required /></label>
              <label>Learning rate<input key={kind + '-rate'} name="learning_rate" type="number" min={kind === 'neural_training' ? 0.00001 : 0.000001} max={kind === 'neural_training' ? 0.1 : 0.001} step="any"
                defaultValue={kind === 'neural_training' ? '0.01' : '0.0001'} required /></label>
            </>}
            {kind === 'neural_training' && <>
              <label>Early stopping patience<input name="patience" type="number" min="1" max="100" defaultValue="20" /></label>
              <label>Weight decay<input name="weight_decay" type="number" min="0" max="0.1" step="any" defaultValue="0.0001" /></label>
              {neural === 'RegularizedIrisNetwork' && <>
                <label>Hidden size<input name="hidden_size" type="number" min="4" max="128" defaultValue="16" /></label>
                <label>Dropout rate<input name="dropout_rate" type="number" min="0" max="0.8" step="any" defaultValue="0.2" /></label>
              </>}
            </>}
            {kind === 'llm_fine_tuning' && <>
              <label>Batch size<input name="batch_size" type="number" min="1" max="4" defaultValue="2" required /></label>
              <label>Token limit<input name="max_length" type="number" min="16" max="128" defaultValue="64" required /></label>
              <label>Trainable layers<input name="num_layers" type="number" min="1" max="2" defaultValue="1" required /></label>
              <label>Seed<input name="seed" type="number" min="0" max="4294967295" defaultValue="42" required /></label>
              <p className="wide card-note">Each completed run saves a new model checkpoint on the worker.</p>
            </>}
            <JobOptions />
            {error && <div className="wide"><ErrorNotice message={error} /></div>}
            <button className="primary wide" disabled={busy}>{busy ? 'Submitting…' : 'Submit training job'}</button>
          </form>}
      </Card>
      <Card title="Training history">{history.data ? <JobTable jobs={history.data.items} /> : <Pending error={history.error} retry={history.refresh} />}</Card>
    </div>
    {submitted && <JobDetails key={submitted.id} id={submitted.id} user={user} />}
  </>
}

function ExperimentTable({ rows, overview }: { rows: Experiment[]; overview?: boolean }) {
  if (!rows.length) return <Pending empty="No experiments match this view." />
  return <div className="table-wrap"><table><thead><tr><th>Model</th><th>Dataset</th><th>Status</th><th>Test accuracy</th><th>Created</th></tr></thead>
    <tbody>{rows.map(row => <tr key={row.experiment_id}><td><a className="table-link" href={'#/experiments/' + row.experiment_id}>{row.model}</a>
      <small className="mono">{shortId(row.experiment_id)}</small></td><td>{row.dataset || '—'}</td>
      <td><Badge status={row.status} /></td><td>
        {overview && row.accuracy != null && <meter aria-hidden="true" min={0} max={1} value={row.accuracy} />}
        {pct(row.accuracy)}</td><td>{time(row.timestamp)}</td>
    </tr>)}</tbody></table></div>
}

export function Experiments({ selected }: { selected?: string }) {
  const [status, setStatus] = useState('')
  const [offset, move] = useState(0)
  const [type, setType] = useState('')
  const filters = new URLSearchParams({ limit: '20', offset: String(offset) })
  if (status) filters.set('status', status)
  if (type) filters.set('experiment_type', type)
  const list = useQuery<ExperimentPage>('/experiments?' + filters)
  const path = selected ? '/experiments/' + selected : null
  const detail = useQuery<Experiment>(path)
  const metrics = useQuery<Page<Measurement>>(path && path + '/metrics')
  const runs = useQuery<Page<{ id: string; epochs_trained: number; history: Metrics }>>(path && path + '/training-runs')
  const benchmarks = useQuery<Page<Benchmark>>(path && path + '/benchmarks')
  const record = detail.data
  const leaderboardParams = record?.dataset_version_id && record?.evaluation_protocol && record.accuracy !== null
    ? new URLSearchParams({ dataset_version_id: record.dataset_version_id, evaluation_protocol: record.evaluation_protocol, ranking: 'models' }) : null
  const leaders = useQuery<{ rank: number; experiment_id: string; model_name: string; score: number }[]>(
    leaderboardParams ? '/leaderboards?' + leaderboardParams : null,
  )
  return <><PageHeader title="Experiment laboratory" description="Review reproducible experiments and compare results within the same evaluation protocol." />
    <Card title="Experiment history"><div className="filter-bar"><label>Status<select value={status}
      onChange={event => { setStatus(event.target.value); move(0) }}><option value="">All statuses</option>
      {['pending', 'running', ...terminal].map(value => <option key={value}>{value}</option>)}</select></label>
      <label>Experiment type<select value={type} onChange={event => { setType(event.target.value); move(0) }}>
        <option value="">All experiments</option>
        <option value="classification">Classification</option>
        <option value="llm_fine_tuning">LLM fine-tuning</option>
        <option value="rag_evaluation">RAG evaluation</option>
        <option value="cache_benchmark">Cache benchmark</option>
        <option value="quantization_benchmark">Quantization benchmark</option>
      </select></label></div>
      {type === 'quantization_benchmark' && <p className="card-note">Open a saved benchmark to compare original and quantized models. <a className="table-link" href="#/evaluation">Check availability in the Evaluation lab</a>.</p>}
      {list.data ? <><ExperimentTable rows={list.data.experiments} />
        <More offset={offset} hasMore={offset + 20 < list.data.total} move={move} /></> : <Pending error={list.error} retry={list.refresh} />}
    </Card>
    {selected && <Card title="Experiment details">{record ? <>
      <div className="detail-heading"><strong>{record.model}</strong><Badge status={record.status} /></div>
      <Facts items={[['Type', titleCase(record.experiment_type)], ['Dataset', record.dataset || '—'],
        ['Training seconds', number(record.training_time)], experimentProtocol(record)]} />
      {metrics.data ? <Facts items={metrics.data.items.map(metric => [
        titleCase(metric.split) + ' · ' + metric.name,
        metric.unit === 'ratio' ? pct(metric.value) : number(metric.value) + (metric.unit ? ' ' + metric.unit : ''),
      ])} /> : <Pending error={metrics.error} retry={metrics.refresh} />}
      {metrics.data && <VariantTable metrics={metrics.data.items} />}
      {runs.data?.items.map(run => <LossChart key={run.id} training={run.history.training_loss || run.history.train_loss} validation={run.history.validation_loss || run.history.val_loss} />)}
      {runs.error && <ErrorNotice message={runs.error} retry={runs.refresh} />}
      {benchmarks.data && <BenchmarkTable rows={benchmarks.data.items} />}
      {benchmarks.error && <ErrorNotice message={benchmarks.error} retry={benchmarks.refresh} />}
      {record.parameters && <JsonDetails title="Experiment configuration" value={record.parameters} />}
    </> : <Pending error={detail.error} retry={detail.refresh} />}</Card>}
    {leaderboardParams && <Card title="Comparable models">
      {leaders.data ? <div className="table-wrap"><table><thead><tr><th>Rank</th><th>Model</th><th>Test accuracy</th></tr></thead>
        <tbody>{leaders.data.map(row => <tr key={row.experiment_id}><td>{row.rank}</td>
          <td><a className="table-link" href={'#/experiments/' + row.experiment_id}>{row.model_name}</a></td><td>{pct(row.score)}</td></tr>)}</tbody></table></div>
        : <Pending error={leaders.error} retry={leaders.refresh} />}
    </Card>}
  </>
}

export function Catalog({ datasets, user }: { datasets: boolean; user: User }) {
  const base = datasets ? '/datasets' : '/models/catalog'
  const [offset, move] = useState(0)
  const [selected, setSelected] = useState<CatalogItem>()
  const [error, setError] = useState('')
  const list = useQuery<Page<CatalogItem>>(base + '?limit=20&offset=' + offset)
  const detailPath = selected ? (datasets ? '/datasets/' : '/models/') + selected.id + '/versions' : null
  const versions = useQuery<Page<Version>>(detailPath)
  const [versionId, setVersionId] = useState('')
  const version = versions.data?.items.find(item => item.id === versionId) ?? versions.data?.items[0]
  const runs = useQuery<ExperimentPage>(!datasets && version ?
    '/experiments?limit=10&model_version_id=' + version.id : null)
  async function register(event: FormEvent<HTMLFormElement>, version: boolean) {
    event.preventDefault(); setError('')
    const values = new FormData(event.currentTarget)
    const payload = version ? { version: values.get('version'), checksum: values.get('checksum') || null,
      total_samples: values.get('total_samples') ? Number(values.get('total_samples')) : null } :
      { name: values.get('name'), task_type: values.get('task_type'), description: values.get('description') }
    try {
      await post(version ? detailPath! : '/datasets', payload)
      if (version) versions.refresh(); else list.refresh()
    } catch (error) { setError((error as Error).message) }
  }
  return <><PageHeader title={datasets ? 'Dataset management' : 'Model registry'}
    description={datasets ? 'Inspect registered datasets and track versions and provenance.' : 'Inspect model versions, parameters, and linked experiment results.'} />
    {error && <ErrorNotice message={error} />}
    <div className="equal-panels">
      <Card title={datasets ? 'Registered datasets' : 'Registered models'}>
        {list.data ? list.data.items.length ? <>
          <div className="catalog-list">{list.data.items.map(row =>
            <button key={row.id} className={selected?.id === row.id ? 'selected' : ''} onClick={() => setSelected(row)}>
              <span><strong>{row.name}</strong><small>{row.framework || row.task_type}</small></span><ArrowRight size={16} />
            </button>)}</div>
          <More offset={offset} hasMore={offset + 20 < list.data.total} move={move} />
        </> : <Pending empty="The catalog is empty." /> : <Pending error={list.error} retry={list.refresh} />}
      </Card>
      <Card title={selected?.name || 'Version details'}>{selected ? <>
        {selected.description && <p className="card-note">{selected.description}</p>}
        {versions.data ? versions.data.items.length ? versions.data.items.map(version => <div key={version.id} className="version-item">
          <Facts items={datasets ? [['Version', version.version], ['Samples', number(version.total_samples, 0)], ['Checksum', version.checksum || '—']]
            : [['Version', version.version], ['Parameters', number(version.parameter_count, 0)]]} />
          <JsonDetails title="Version configuration" value={version.configuration} />
        </div>) : <Pending empty="No versions are visible." /> : <Pending error={versions.error} retry={versions.refresh} />}
        {!datasets && version && <>
          <label>Experiments for version<select value={version.id} onChange={event => setVersionId(event.target.value)}>
            {versions.data?.items.map(item => <option key={item.id} value={item.id}>{item.version}</option>)}
          </select></label>
          {runs.data ? <ExperimentTable rows={runs.data.experiments} /> : <Pending error={runs.error} retry={runs.refresh} />}
        </>}
        {datasets && user.role !== 'viewer' && selected.name !== 'Iris' && selected.name !== 'evalarena_training' &&
          <form className="form-grid" onSubmit={event => void register(event, true)}>
            <label>Version<input name="version" maxLength={50} required /></label>
            <label>Samples<input name="total_samples" type="number" min="1" /></label>
            <label className="wide">SHA-256 checksum<input name="checksum" pattern="[a-f0-9]{64}" /></label>
            <button className="wide">Register version metadata</button>
          </form>}
      </> : <Pending empty="Select a catalog entry to view its versions." />}</Card>
    </div>
    {datasets && user.role !== 'viewer' && <Card title="Register dataset metadata">
      <form className="form-grid" onSubmit={event => void register(event, false)}>
        <label>Dataset name<input name="name" maxLength={150} required /></label>
        <label>Task type<select name="task_type"><option>classification</option><option>retrieval</option><option>language_modeling</option></select></label>
        <label className="wide">Description<textarea name="description" maxLength={2500} rows={2} /></label>
        <button className="primary">Register dataset</button>
      </form>
      <p className="card-note">Registration stores metadata. Training uses the server-managed datasets listed in the training laboratory.</p>
    </Card>}
  </>
}
