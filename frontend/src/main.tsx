import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, Beaker, Boxes, BrainCircuit, ChevronRight, CircleUserRound, Database, FlaskConical,
  Gauge, LayoutDashboard, Layers3, LogOut, Menu, Moon, PanelLeft, SquareTerminal, ShieldCheck, Sun, X } from 'lucide-react'
import { api, login, logout, onExpired, refreshSession, type User } from './api'
import { ErrorNotice, Pending, useQuery } from './ui'
import { Catalog, Experiments, Jobs, Monitoring, Overview, Training } from './workspace'
import { Account, Admin, Agents, Evaluation } from './labs'
import { Playground } from './playground'
import './styles.css'
import './shell.css'
import './overview.css'
import './engineering.css'
import { Laboratory } from './verity'

let brand = 'Axis'
let workflow = false

const navigation = [
  ['Workspace', [
    ['overview', 'Overview', LayoutDashboard], ['models', 'Model registry', Boxes], ['datasets', 'Datasets', Database],
  ]],
  ['AI engineering', [
    ['training', 'Training lab', FlaskConical], ['experiments', 'Experiments', Beaker],
    ['playground', 'LLM Playground', SquareTerminal],
    ['evaluation', 'Evaluation lab', Gauge], ['agents', 'Agent lab', BrainCircuit],
  ]],
  ['Operations', [['jobs', 'Job center', Layers3], ['monitoring', 'Monitoring', Activity]]],
  ['Settings', [['account', 'Account', CircleUserRound], ['admin', 'Administration', ShieldCheck]]],
] as const

function Brand() {
  return <div className="brand">
    <svg aria-hidden="true" viewBox="0 0 36 36" width="32" height="32">
      <path fill="currentColor" d="m2 10 16-9 16 9-16 9z"/>
      <path fill="currentColor" opacity=".76" d="m2 18 5-3 11 6 11-6 5 3-16 9z"/>
      <path fill="currentColor" opacity=".5" d="m2 26 5-3 11 6 11-6 5 3-16 9z"/>
    </svg>
    <span>{brand}</span>
  </div>
}

function initialTheme() {
  try {
    const saved = localStorage.getItem('evalarena-theme')
    if (saved === 'dark' || saved === 'light') return saved
  } catch { /* Storage can be disabled by the browser. */ }
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

function ThemeSwitch() {
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === 'dark')
  const label = dark ? 'Switch to light theme' : 'Switch to dark theme'
  function toggle() {
    const theme = dark ? 'light' : 'dark'
    document.documentElement.dataset.theme = theme
    setDark(!dark)
    try { localStorage.setItem('evalarena-theme', theme) } catch { /* Keep the current tab's choice. */ }
  }
  return <button type="button" className="icon-button theme" title={label} aria-label={label} onClick={toggle}>
    {dark ? <Sun size={18} /> : <Moon size={18} />}
  </button>
}

function Login({ signedIn }: { signedIn: (user: User) => void }) {
  const options = useQuery<{ registration_enabled: boolean }>('/auth/options')
  const [register, setRegister] = useState(false)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy(true); setError('')
    const form = new FormData(event.currentTarget)
    try { signedIn(await login(String(form.get('email')), String(form.get('password')), register)) }
    catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }
  return <main className="signin"><ThemeSwitch /><Brand /><section className="signin-card">
    <h1>{register ? 'Create an account' : 'Sign in to '+brand}</h1>
    <p>Evaluate your models and review private technical reports.</p>
    <form onSubmit={submit}>
      <label>Email address<input type="email" name="email" autoComplete="username" required maxLength={254} /></label>
      <label>Password<input type="password" name="password" autoComplete={register ? 'new-password' : 'current-password'}
        required minLength={12} maxLength={256} /></label>
      {error && <ErrorNotice message={error} />}
      <button className="primary" disabled={busy}>{busy ? 'Please wait…' : register ? 'Create account' : 'Sign in'}</button>
    </form>
    {(options.data?.registration_enabled || register) && <button className="text-button" onClick={() => { setRegister(!register); setError('') }}>
      {register ? 'Back to sign in' : 'Register an account'}
    </button>}
  </section></main>
}

function currentRoute() {
  const [page, raw] = window.location.hash.replace(/^#\/?/, '').split('/')
  return { page: page || (workflow ? 'lab' : 'overview'), id: raw && /^[a-f0-9-]{32,36}$/i.test(raw) ? raw : undefined }
}

function App() {
  const [user, setUser] = useState<User>()
  const [checking, setChecking] = useState(true)
  const [sessionError, setSessionError] = useState('')
  const [route, setRoute] = useState(currentRoute)
  const [collapsed, setCollapsed] = useState(false)
  const drawer = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 901px)')
    function closeOnDesktop() { if (desktop.matches) drawer.current?.close() }
    desktop.addEventListener('change', closeOnDesktop)
    return () => desktop.removeEventListener('change', closeOnDesktop)
  }, [])
  useEffect(() => {
    let active = true
    onExpired(() => { if (active) setUser(undefined) })
    async function restore() {
      try {
        const valid = await refreshSession()
        if (valid && active) setUser(await api<User>('/auth/me'))
      } catch { if (active) setSessionError('The API could not be reached.') }
      finally { if (active) setChecking(false) }
    }
    const navigate = () => { setRoute(currentRoute()); drawer.current?.close(); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', navigate)
    void restore()
    return () => { active = false; onExpired(() => {}); window.removeEventListener('hashchange', navigate) }
  }, [])
  if (checking) return <main className="signin"><Brand /><Pending /></main>
  if (!user) return <><Login signedIn={identity => { setUser(identity); setSessionError('') }} />
    {sessionError && <div className="session-error"><ErrorNotice message={sessionError} /></div>}</>

  const sections = navigation.map(([label, items]) => ({
    label, items: items.filter(([key]) => key !== 'admin' || user.role === 'admin'),
  }))
  const section = sections.find(group => group.items.some(([key]) => key === route.page)) ?? sections[0]
  const current = section.items.find(([key]) => key === route.page) ?? section.items[0]
  const screens = {
    overview: <Overview user={user} />, models: <Catalog key="models" datasets={false} user={user} />,
    datasets: <Catalog key="datasets" datasets user={user} />, training: <Training user={user} />,
    playground: <Playground user={user} />, experiments: <Experiments selected={route.id} />, evaluation: <Evaluation user={user} />,
    agents: <Agents selected={route.id} user={user} />, jobs: <Jobs selected={route.id} user={user} />,
    monitoring: <Monitoring />, account: <Account user={user} />,
    admin: user.role === 'admin' ? <Admin user={user} /> : <ErrorNotice message="Administrator access is required." />,
  }
  async function signOut() {
    try { await logout(); setSessionError('') }
    catch { setSessionError('Sign-out could not be confirmed. Try again.') }
  }
  if (route.page === 'lab') return <div className="mv">
    <header className="mv-bar"><a href="#/lab"><Brand /></a>
      <a href="#/overview">Advanced tools</a><ThemeSwitch />
      <button className="text-button" onClick={()=>void signOut()}>Sign out</button>
    </header>
    {sessionError && <ErrorNotice message={sessionError} />}
    <Laboratory user={user} id={route.id}/>
  </div>
  const close = () => drawer.current?.close()
  const sidebar = <>
    <a href={workflow?'#/lab':'#/overview'} className="brand-link" aria-label={brand+' home'} onClick={close}><Brand /></a>
    <nav aria-label="Workspace navigation">
      {workflow && <a className="button" href="#/lab" onClick={close}>Evaluate a model</a>}
      {sections.map(({ label, items }) => <div className="nav-section" key={label}>
        <p>{label}</p>
        {items.map(([key, title, Icon]) => <a key={key} aria-current={route.page === key ? 'page' : undefined}
          href={'#/' + key} aria-label={title} title={collapsed ? title : undefined} onClick={close}>
          <Icon size={17} aria-hidden="true" /><span>{title}</span>
        </a>)}
      </div>)}
    </nav>
    <a className="sidebar-profile" href="#/account" aria-label={'Account for ' + user.email} onClick={close}>
      <span className="avatar">{user.email.slice(0, 2).toUpperCase()}</span>
      <span><strong>{user.email}</strong><small>{user.role}</small></span>
      <ChevronRight size={15} />
    </a>
  </>
  const collapseLabel = collapsed ? 'Expand sidebar' : 'Collapse sidebar'
  return <div className={collapsed ? 'shell compact' : 'shell'}>
    <a href="#main-content" className="skip" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>Skip to content</a>
    <aside className="sidebar">{sidebar}</aside>
    <dialog ref={drawer} className="drawer" aria-label="Navigation"
      onClick={event => { if (event.clientX > event.currentTarget.getBoundingClientRect().right) close() }}>
      <button className="icon-button close-nav" aria-label="Close navigation" onClick={close}><X size={19} /></button>
      {sidebar}
    </dialog>
    <div className="workspace">
      <div className="topbar">
        <button className="icon-button mobile-menu" aria-label="Open navigation" aria-haspopup="dialog"
          onClick={() => drawer.current?.showModal()}><Menu size={20} /></button>
        <button className="icon-button collapse" aria-label={collapseLabel} title={collapseLabel}
          aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}><PanelLeft size={18} /></button>
        <span className="breadcrumb"><span>{section.label}</span><ChevronRight size={14} /><strong>{current[1]}</strong></span>
        <ThemeSwitch />
        <button className="text-button signout" aria-label="Sign out" onClick={() => void signOut()}>
          <LogOut size={16} /><span>Sign out</span>
        </button>
      </div>
      <main id="main-content" tabIndex={-1} className="content">
        {sessionError && <ErrorNotice message={sessionError} />}
        {Object.hasOwn(screens, route.page) ? screens[route.page as keyof typeof screens] : screens.overview}
      </main>
    </div>
  </div>
}

document.documentElement.dataset.theme = initialTheme()
async function start() {
  try {
    const response=await fetch('/api/v1/auth/brand',{signal:AbortSignal.timeout(4500)})
    if (response.ok) {
      const config=await response.json()
      if (typeof config.name==='string' && config.name) {
        brand=config.name
        workflow=true
      }
    }
  } catch { /* Older APIs can still serve the existing workspace. */ }
  document.title=brand+' · Model evaluation'
  createRoot(document.getElementById('root')!).render(<App />)
}
void start()
