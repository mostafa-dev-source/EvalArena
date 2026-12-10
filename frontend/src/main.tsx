import { useEffect, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, Beaker, Boxes, BrainCircuit, CircleUserRound, Database, FlaskConical, Gauge,
  LayoutDashboard, Layers3, LogOut, Menu, ShieldCheck, Waypoints, X } from 'lucide-react'
import { api, login, logout, onExpired, refreshSession, type User } from './api'
import { ErrorNotice, Pending, useQuery } from './ui'
import { Catalog, Experiments, Jobs, Monitoring, Overview, Training } from './workspace'
import { Account, Admin, Agents, Evaluation } from './labs'
import './styles.css'

const workspace = [
  ['overview', 'Overview', LayoutDashboard], ['models', 'Model registry', Boxes],
  ['datasets', 'Datasets', Database], ['training', 'Training lab', FlaskConical],
  ['experiments', 'Experiments', Beaker], ['evaluation', 'Evaluation lab', Gauge],
  ['agents', 'Agent lab', BrainCircuit], ['jobs', 'Job center', Layers3],
] as const
const settings = [
  ['monitoring', 'Monitoring', Activity], ['account', 'Account', CircleUserRound],
  ['admin', 'Administration', ShieldCheck],
] as const

function Brand() {
  return <div className="brand"><span className="brand-symbol"><Waypoints size={23} strokeWidth={2.2} /></span><span>EvalArena<small>AI ENGINEERING LAB</small></span></div>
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
  return <main className="signin"><Brand /><section className="signin-card">
    <h1>{register ? 'Create an account' : 'Sign in to EvalArena'}</h1>
    <p>Access your training jobs, evaluation results, and experiments.</p>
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
  return { page: page || 'overview', id: raw && /^[a-f0-9-]{32,36}$/i.test(raw) ? raw : undefined }
}

function App() {
  const [user, setUser] = useState<User>()
  const [checking, setChecking] = useState(true)
  const [sessionError, setSessionError] = useState('')
  const [route, setRoute] = useState(currentRoute)
  const [menu, setMenu] = useState(false)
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
    const navigate = () => { setRoute(currentRoute()); setMenu(false); window.scrollTo(0, 0) }
    window.addEventListener('hashchange', navigate)
    void restore()
    return () => { active = false; onExpired(() => {}); window.removeEventListener('hashchange', navigate) }
  }, [])
  if (checking) return <main className="signin"><Brand /><Pending /></main>
  if (!user) return <><Login signedIn={identity => { setUser(identity); setSessionError('') }} />
    {sessionError && <div className="session-error"><ErrorNotice message={sessionError} /></div>}</>

  const sections = [
    ['Workspace', workspace], ['Settings', settings.filter(item => item[0] !== 'admin' || user.role === 'admin')],
  ] as const
  const pageName = sections.flatMap(([, items]) => [...items]).find(([key]) => key === route.page)?.[1] || 'Overview'
  const screens = {
    overview: <Overview user={user} />, models: <Catalog key="models" datasets={false} user={user} />,
    datasets: <Catalog key="datasets" datasets user={user} />, training: <Training user={user} />,
    experiments: <Experiments selected={route.id} />, evaluation: <Evaluation user={user} />,
    agents: <Agents selected={route.id} user={user} />, jobs: <Jobs selected={route.id} user={user} />,
    monitoring: <Monitoring />, account: <Account user={user} />,
    admin: user.role === 'admin' ? <Admin user={user} /> : <ErrorNotice message="Administrator access is required." />,
  }
  async function signOut() {
    try { await logout(); setSessionError('') }
    catch { setSessionError('Sign-out could not be confirmed. Try again.') }
  }
  return <div className="shell">
    <a href="#main-content" className="skip" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>Skip to content</a>
    {menu && <button className="menu-overlay" aria-label="Close navigation" onClick={() => setMenu(false)} />}
    <aside className={'sidebar' + (menu ? ' open' : '')}>
      <a href="#/overview" className="brand-link" aria-label="EvalArena overview"><Brand /></a>
      <button className="icon-button close-nav" aria-label="Close navigation" onClick={() => setMenu(false)}><X size={19} /></button>
      <nav aria-label="Workspace navigation">{sections.map(([label, items]) => <div className="nav-section" key={label}>
        <p>{label}</p>{items.map(([key, title, Icon]) => <a aria-current={route.page === key ? 'page' : undefined}
          href={'#/' + key} className={route.page === key ? 'active' : ''} key={key}><Icon size={17} />{title}</a>)}
      </div>)}</nav>
      <a className="sidebar-profile" href="#/account"><span className="avatar">{user.email.slice(0, 2).toUpperCase()}</span>
        <span><strong>{user.email}</strong><small>{user.role}</small></span></a>
    </aside>
    <div className="workspace">
      <div className="topbar"><div>
        <button className="icon-button mobile-menu" aria-label="Open navigation" aria-expanded={menu} onClick={() => setMenu(!menu)}><Menu size={19} /></button>
        <span className="breadcrumb">Workspace <i>/</i> <strong>{pageName}</strong></span>
      </div><button className="text-button" onClick={() => void signOut()}><LogOut size={16} /> Sign out</button></div>
      <main id="main-content" tabIndex={-1} className="content">
        {sessionError && <ErrorNotice message={sessionError} />}
        {Object.hasOwn(screens, route.page) ? screens[route.page as keyof typeof screens] : screens.overview}
      </main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<App />)
