import { useEffect, useState, type FormEvent } from 'react'
import { ArrowRight, Check, ChevronLeft, CircleAlert, CircuitBoard, Cpu, FileDown, History, Pause, Play, Upload, X } from 'lucide-react'
import { api, post, type User } from './api'
import { Badge, ErrorNotice, Pending, time, useQuery } from './ui'
import './verity.css'

type Target = { provider: string; model: string; id?: string; format?: string; required_mib?: number; inspection?: string }
type Resources = { available_mib: number; disk_mib: number; cpu_percent: number }
type Catalog = { targets: Target[]; resources: Resources; version: string; tests: Record<string,string>
  providers: {id:string;label:string;needs_key:boolean;accepts_key:boolean}[]; vault:boolean; upload_limit:number }
type Estimate = {calls_planned:number; token_budget:number; estimated_usd:number|null}
type Entry = { id:string; model:string; profile:string; created:string; score:number|null; state:string }
type CheckRow = { id:string; label:string; state:string; reason?:string; observed?:string; expected?:string; elapsed_ms?:number }
type Finding = { id:string; title:string; severity:string; cause:string; confidence:string; steps:string[]; expected:string
  observed:string; risk:string; verify:string; alternatives:string; status:string }
type Settings = { prefix:string; max_tokens:number }
type Run = { id:string; target:Target; state:string; phase:string; resources:Resources; checks:CheckRow[]; findings:Finding[]
  config:Settings & {profile:string}; required_mib:number; reason?:string; token_budget:number; created:string; worker_online?:boolean
  log:{at:string;message:string}[]; parent?:{id:string;score:number|null}
  summary?:{ score:number|null; passed:number; tested:number; skipped:number; decision:string
    comparison:{check:string;before:string;after:string;change:string}[] }
  proposal?:{label:string;settings:Settings} }
const root='/verity'
const token = (t:Target) => t.id || t.provider+'/'+t.model
const label = (t:Target) => t.provider==='fine-tuned' ? 'Fine-tuned GPT-2 · '+t.model.slice(0,8) : t.model
const message = (e:unknown) => e instanceof Error ? e.message : 'Request failed'
const terminal=['completed','cancelled','blocked','failed']

async function upload(file:File, max:number, update:(n:number)=>void) {
  if (!file.size || file.size>max) throw Error('Choose a nonempty model up to '+max/1048576+' MiB.')
  const id=crypto.randomUUID()
  const chunk=120*1024
  for(let offset=0; offset<file.size; offset+=chunk) {
    const final=offset+chunk>=file.size
    const query=new URLSearchParams({offset:String(offset),name:file.name,final:String(final)})
    const data=await api<Target>(root+'/uploads/'+id+'?'+query,{method:'POST',
      headers:{'Content-Type':'application/octet-stream'},body:file.slice(offset,offset+chunk)})
    update(Math.min(100,Math.round((offset+chunk)*100/file.size)))
    if(final) return data
  }
  throw Error('Empty file')
}

function Cost({request}:{request:string}) {
  const [result,setResult]=useState<{request:string;data?:Estimate}>()
  useEffect(()=>{
    let active=true
    const timer=setTimeout(async()=>{
      try {
        const data=await post<Estimate>(root+'/estimate',JSON.parse(request))
        if(active) setResult({request,data})
      } catch { if(active) setResult({request}) }
    },400)
    return ()=>{active=false;clearTimeout(timer)}
  },[request])
  const estimate=result?.data
  return <p>Benchmark prompts will go to the selected endpoint. Provider fees may apply.{' '}
    {result?.request!==request?'Estimating usage…':estimate?
      <>{estimate.calls_planned} planned calls · up to {estimate.token_budget} output tokens including retries.{' '}
        {estimate.estimated_usd==null?'Pricing unavailable.':'Estimated USD '+estimate.estimated_usd.toFixed(6)+'. Actual charges may vary.'}</>:
      'No estimate available. Choose a valid profile and tests.'}</p>
}

function Connect({catalog,refresh,open}:{catalog:Catalog;refresh:()=>void;open:(id:string)=>void}) {
  const [choice,choose]=useState('')
  const [mode,setMode]=useState('models')
  const [profile,setProfile]=useState('standard')
  const [purpose,setPurpose]=useState('')
  const [checks,setChecks]=useState<string[]>([])
  const [provider,setProvider]=useState(catalog.providers[0]?.id || '')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [progress,setProgress]=useState(0)
  const current=catalog.targets.find(t=>token(t)===choice) || catalog.targets[0]
  const selected=catalog.providers.find(p=>p.id===provider)
  const isFile=current?.provider==='file'
  const staticOnly=isFile && current.format!=='Iris linear classifier'
  async function act(fn:()=>Promise<void>) {
    setBusy(true); setError('')
    try {await fn()} catch(e) {setError(message(e))} finally {setBusy(false)}
  }
  async function submit(e:FormEvent<HTMLFormElement>){
    e.preventDefault()
    const f=new FormData(e.currentTarget)
    await act(async()=>{
      if(mode!=='models') {
        const target=mode==='upload' ? await upload(f.get('file') as File,catalog.upload_limit,setProgress) :
          await post<Target>(root+'/models',{model:f.get('model'),provider,key:f.get('key') || null})
        choose(token(target)); setMode('models'); setProfile('standard'); setPurpose(''); setChecks([]); refresh();setProgress(0)
        return
      }
      const tests=f.getAll('test')
      if(profile==='custom' && !staticOnly && !tests.length) throw Error('Select at least one test.')
      const run=await post<Run>(root+'/runs',{provider:current.id?'registered':current.provider,
        model:current.id || current.model,profile:staticOnly?'quick':profile,use_case:f.get('purpose') || '',tests})
      open(run.id)
    })
  }
  return <>
    <p className="mv-kicker">Model evaluation</p>
    <h1>What would you like to test?</h1>
    <p className="mv-lead">Choose a model. We’ll check compatibility, run the relevant tests and explain what to improve.</p>
    <div className="mv-card">
      <div className="mv-switch">{[['models','Available models'],['upload','Upload file'],['connect','Connect provider']].map(([key,title])=>
        <button key={key} aria-pressed={mode===key} disabled={busy} onClick={()=>{setMode(key);setError('');setProgress(0)}}>{title}</button>)}</div>
      <form key={mode} onSubmit={submit}>
      {mode==='models' && (current ? <>
        <label>Model<select value={token(current)} onChange={e=>{choose(e.target.value);setProfile('standard');setChecks([])}}>
          {catalog.targets.map(t=><option value={token(t)} key={token(t)}>{label(t)} · {t.format || t.provider}{t.id?' · '+t.id.slice(0,6):''}</option>)}
        </select></label>
        <div className="mv-inline"><small>{current.inspection || (current.required_mib ? 'Estimated memory · '+current.required_mib+' MiB' : 'Compatibility checked at start')}</small>
          {current.id && <button className="text-button" type="button" disabled={busy} onClick={()=>{
            if(window.confirm('Delete this private connection or file record? Existing reports will remain.'))
              void act(async()=>{await api(root+'/models/'+current.id,{method:'DELETE'});choose('');refresh()})
          }}>Remove</button>}</div>
        {staticOnly ? <p>Only file structure and identity can be inspected here. No code or inference will run.</p> : <>
          <label>Intended use (optional)<input name="purpose" value={purpose} onChange={e=>setPurpose(e.target.value)} maxLength={240} placeholder="For example, a coding assistant or a RAG search tool" /></label>
          <details><summary>Evaluation settings · {profile}</summary>
            <label>Profile<select value={profile} onChange={e=>setProfile(e.target.value)}>
              <option value="quick">Quick</option><option value="standard">Standard</option>
              <option value="deep">Deep</option><option value="custom">Custom</option>
            </select></label>
            {profile==='custom' && <div className="mv-grid">{Object.entries(catalog.tests).filter(([id])=>isFile===['classification','stability'].includes(id)).map(([id,title])=>
              <label key={id}><input type="checkbox" name="test" value={id} checked={checks.includes(id)}
                onChange={e=>setChecks(e.target.checked?[...checks,id]:checks.filter(k=>k!==id))}/>{title}</label>)}</div>}
            <small>Quick uses four core text probes. Standard adds reasoning and reliability checks. Deep includes the reference index. Dependencies are included automatically.</small>
          </details>
          {current.id && !isFile && <Cost request={JSON.stringify({provider:'registered',model:current.id,
            profile,use_case:purpose,tests:profile==='custom'?checks:[]})}/>}
        </>}
      </> : <p>No connected models yet. Upload a supported file or connect a provider to begin.</p>)}
      {mode==='upload' && <>
        <label>Model file<input name="file" type="file" required accept=".json,.safetensors,.onnx,.gguf"/></label>
        <p>Up to 16 MiB. GGUF, ONNX, SafeTensors and LoRA files receive structural checks. Raw uploads are discarded after inspection.</p>
        <details><summary>Run a numeric classifier</summary><p>Upload JSON with a 3 × 4 weights array and three bias values, or F32 SafeTensors named weight [3, 4] and bias [3]. We check accuracy and repeatability on the Iris holdout. Only finite numeric coefficients are stored.</p></details>
        {busy && <progress max={100} value={progress} aria-label="Uploaded" />}
      </>}
      {mode==='connect' && (selected ? <>
        <label>Provider<select value={provider} onChange={e=>setProvider(e.target.value)}>{catalog.providers.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}</select></label>
        <label>Model identifier<input name="model" maxLength={120} required /></label>
        {catalog.vault && selected.accepts_key && <label>API key<input key={provider} name="key" type="password" autoComplete="off" required={selected.needs_key} maxLength={2048}/></label>}
        <small>Only administrator-approved destinations are available. Saved keys are encrypted. The first test validates the provider response.</small>
      </> : <p>No hosted providers are configured. Ask the operator to enable the credential vault or an approved endpoint. Installed models remain available.</p>)}
      {error && <ErrorNotice message={error}/>}
      {(mode==='upload'||(mode==='models' && current)||(mode==='connect' && selected)) &&
        <button className="primary mv-start" disabled={busy}>{busy?'Working…':mode==='upload'?'Validate file':mode==='connect'?'Save connection':staticOnly?'Start inspection':'Start evaluation'}
          {mode==='upload'?<Upload size={17}/>:<ArrowRight size={17}/>}</button>}
      </form>
    </div>
    <footer><Cpu size={15}/> {catalog.resources.available_mib} MiB available at discovery · {catalog.version} · Private records expire after 30 days of inactivity</footer>
  </>
}

function RunView({id,open,canEdit}:{id:string;open:(id:string)=>void;canEdit:boolean}) {
  const [done,setDone]=useState(false)
  const url=root+'/runs/'+id
  const result=useQuery<Run>(url,done?0:2500)
  const [failure,fail]=useState('')
  const [busy,setBusy]=useState(false)
  const [report,setReport]=useState('')
  const run=result.data
  useEffect(()=>{ if(run?.summary) setDone(true) },[run?.summary])
  if(!run || result.error) return <Pending error={result.error} retry={result.refresh}/>
  const summary=run.summary
  const planned=run.checks.filter(r=>r.state!=='skipped')
  const finished=planned.filter(r=>!['pending','running'].includes(r.state))
  const percent=summary?100:Math.round(100*finished.length/Math.max(1,planned.length))
  const active=!terminal.includes(run.state)
  async function action(fn:()=>Promise<void>) {
    setBusy(true); fail('')
    try {await fn()} catch(e) {fail(message(e))} finally {setBusy(false)}
  }
  function control(command:string){
    void action(async()=>{await post(url+'/control/'+command);result.refresh()})
  }
  function retest(apply:boolean) {
    if(!window.confirm(apply?'Approve these settings for a new run? Your original model and run stay unchanged. Provider fees may apply.':'Start another evaluation with these settings? Provider fees may apply.'))return
    void action(async()=>{const next=await post<Run>(url+'/retest',{action:apply?'apply':'repeat',approved:true});open(next.id)})
  }
  function download(kind:string){
    void action(async()=>{
      const data=await api<{content:string}>(url+'/report/'+kind)
      const link=document.createElement('a')
      const blob=URL.createObjectURL(new Blob([data.content],{type:kind==='html'?'text/html;charset=utf-8':'text/plain;charset=utf-8'}))
      link.href=blob; link.download='evaluation-'+id.slice(0,8)+'.'+kind; link.click()
      setTimeout(()=>URL.revokeObjectURL(blob),30000)
    })
  }
  return <>
    <p className="mv-kicker">{run.config.profile} · {time(run.created)}</p>
    <h1>{label(run.target)}</h1>
    <div className="mv-card">
      <div className="mv-inline" aria-live="polite"><h2>{summary?.decision || run.phase}</h2><Badge status={run.state}/></div>
      {summary ? <div className="mv-score"><strong>{summary.score==null?'Unscored':summary.score+' / 100'}</strong>
        <p>{summary.passed} of {summary.tested} model checks passed · {summary.skipped} skipped<br/>Only attempted model checks count. Errors receive zero.</p></div>
        : <><progress aria-label="Evaluation progress" value={percent} max={100}/><p>{finished.length} complete · {planned.length-finished.length} remaining · {run.findings.length} issues</p></>}
      <p><Cpu size={14}/> {run.resources.available_mib} MiB available at last sample · {run.required_mib} MiB estimated · {run.resources.cpu_percent}% CPU</p>
      {run.reason && <p>{run.reason}</p>}
      {active && run.worker_online===false && run.state!=='paused' && <p role="status">No recent worker signal. Your progress is saved. You can wait for the worker to reconnect or cancel this run.</p>}
      {!summary && run.log.length>0 && <p>{run.log.at(-1)?.message}</p>}
      {active && canEdit && <div className="mv-actions">
        {run.state==='paused'?<button disabled={busy} onClick={()=>control('resume')}><Play size={15}/> Resume</button>:
          <button disabled={busy || ['pausing','cancelling'].includes(run.state)} onClick={()=>control('pause')}><Pause size={15}/> Pause</button>}
        <button disabled={busy || run.state==='cancelling'} onClick={()=>control('cancel')}><X size={15}/> Cancel</button>
      </div>}
      {run.parent && <p>Previous score <a href={'#/lab/'+run.parent.id}>{run.parent.score??'Unscored'}</a></p>}
      {summary?.comparison.map(d=><p key={d.check}>{d.check} · {d.before} → {d.after} ({d.change})</p>)}
      {summary && <div className="mv-actions">
        <button className="primary" onClick={()=>void action(async()=>{
          setDone(true)
          const doc=await api<{content:string}>(url+'/report/html')
          setReport(doc.content)
        })}><FileDown size={16}/> Read report / PDF</button>
        {['html','json','md'].map(kind=><button key={kind} onClick={()=>download(kind)}>{kind==='md'?'Markdown':kind.toUpperCase()}</button>)}
      </div>}
      {failure && <ErrorNotice message={failure}/>}
    </div>
    {report && <div className="mv-card"><div className="mv-inline"><h2>Technical report</h2>
      <button onClick={()=>document.querySelector<HTMLIFrameElement>('#mv-report')?.contentWindow?.print()}>Print / Save PDF</button></div>
      <iframe id="mv-report" title="Technical report" sandbox="allow-same-origin allow-modals" srcDoc={report}/></div>}
    {run.findings.length>0 && <section className="mv-card"><h2>Findings · {run.findings.length}</h2>
      {run.findings.map(f=><details key={f.id}><summary>{f.severity} · {f.title}</summary>
        <p>{f.status} · {f.expected}</p><pre>{f.observed}</pre>
        <p>{f.cause} ({f.confidence.toLowerCase()} confidence). {f.alternatives}</p>
        <ol>{f.steps.map(s=><li key={s}>{s}</li>)}</ol><p>{f.risk} {f.verify}</p>
      </details>)}</section>}
    <section className="mv-card"><h2>Test sequence</h2>
      {run.checks.map(r=><details key={r.id}><summary><span className="mv-inline"><span>{r.state==='passed'?<Check size={14}/>:['failed','error'].includes(r.state)?<CircleAlert size={14}/>:null} {r.label}</span><Badge status={r.state}/></span></summary>
        {r.reason && <p>{r.reason}</p>}{r.expected && <p>Expected · {r.expected}</p>}{r.observed && <pre>{r.observed}</pre>}
        {r.elapsed_ms!=null && <p>{r.elapsed_ms} ms elapsed</p>}{r.state==='pending' && <p>Waiting for the preceding checks.</p>}
      </details>)}
    </section>
    {summary && canEdit && <section className="mv-card"><h2>Retest</h2>
      {run.proposal && <><p>{run.proposal.label}. Changes affect only the new evaluation.</p>
        <pre>Output tokens · {run.config.max_tokens} → {run.proposal.settings.max_tokens}{'\n'}Prompt prefix · {run.config.prefix || 'None'} → {run.proposal.settings.prefix || 'None'}</pre>
        <button className="primary" disabled={busy} onClick={()=>retest(true)}>Approve and retest</button></>}
      <div className="mv-actions"><button disabled={busy} onClick={()=>retest(false)}>Repeat unchanged</button>
      <button className="danger" disabled={busy} onClick={()=>{if(window.confirm('Permanently delete this evaluation and its report?'))void action(async()=>{await api(url,{method:'DELETE'});open('')})}}>Delete record</button></div>
    </section>}
  </>
}

export function Laboratory({user,id}:{user:User;id?:string}) {
  const catalog=useQuery<Catalog>(id?null:root+'/catalog')
  const history=useQuery<Entry[]>(id?null:root+'/runs')
  const canEdit=user.role!=='viewer'
  function open(uid:string){window.location.hash='/lab'+(uid?'/'+uid:'')}
  return <main className="mv-main">
    {id?<><button className="text-button" onClick={()=>open('')}><ChevronLeft size={16}/> Evaluations</button>
      <RunView id={id} key={id} open={open} canEdit={canEdit}/></>:
      <>{!canEdit?<h1>Your evaluations</h1>:catalog.data && !catalog.error?
        <Connect catalog={catalog.data} refresh={catalog.refresh} open={open}/>:
        <Pending error={catalog.error} retry={catalog.refresh}/>}
        <section className="mv-history"><h2><History size={18}/> Recent evaluations</h2>
        {history.data && !history.error ? history.data.length?history.data.map(r=>
          <a key={r.id} href={'#/lab/'+r.id}><CircuitBoard size={19}/><span>{r.model}<small>{time(r.created)} · {r.profile}</small></span>
          <Badge status={r.state}/><strong>{r.score??'—'}</strong></a>):<p>Finished reports and runs in progress will appear here.</p>:<Pending error={history.error} retry={history.refresh}/>}</section>
      </>}
  </main>
}
