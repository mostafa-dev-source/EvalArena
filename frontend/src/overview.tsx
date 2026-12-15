import { ArrowUpRight, BrainCircuit, Database, Gauge, GitCompareArrows } from 'lucide-react'
import { Card, number, titleCase } from './ui'
import type { User } from './api'

export type Summary = { counts: Record<string, number>; job_statuses: Record<string, number> }

const totals = [
  ['models', 'Registered models'],
  ['datasets', 'Datasets'],
  ['experiments', 'Experiments'],
  ['jobs', 'Background jobs'],
] as const

// Isometric resource symbols, independent of the values on the cards.
function ResourceIcon({ name }: { name: typeof totals[number][0] }) {
  return <svg className="resource" viewBox="0 0 80 76" aria-hidden="true" stroke="currentColor"
    strokeWidth="1.4" strokeLinejoin="round" fill="none">
    {name === 'models' && <>
      <path fill="currentColor" fillOpacity=".1" d="M40 4 70 21v34L40 72 10 55V21Z"/>
      <path fill="currentColor" fillOpacity=".22" d="M40 38 70 21v34L40 72Z"/>
      <path d="M10 21 40 38 70 21M40 38v34M25 12.5l30 17v34M55 12.5l-30 17v34M10 38l30 17 30-17"/>
    </>}
    {name === 'datasets' && [40,24,8].map(y => <g key={y} transform={'translate(0 ' + y + ')'}>
      <path fill="var(--surface)" d="M12 10v10a28 11 0 0 0 56 0V10"/>
      <path fill="currentColor" fillOpacity=".18" d="M12 10v10a28 11 0 0 0 56 0V10"/>
      <ellipse cx="40" cy="10" rx="28" ry="11" fill="var(--surface)" />
      <ellipse cx="40" cy="10" rx="28" ry="11" fill="currentColor" fillOpacity=".08" />
      <path d="M20 22l4 1.5" strokeLinecap="round" />
    </g>)}
    {name === 'experiments' && <>
      <path fill="currentColor" fillOpacity=".09" d="M40 6 72 55 40 71 8 55Z"/>
      <path fill="currentColor" fillOpacity=".15" d="M40 6v65L72 55Z"/>
      <path d="M8 55l32-17 32 17M40 6v32" strokeDasharray="3 3"/>
      <path d="M24 30.5 40 38l16-7.5M24 30.5v33l32-33v33Z"/>
      {[[40,6],[8,55],[72,55],[40,71],[24,30.5],[56,30.5],[40,47]].map(([x,y]) =>
        <circle key={x + '-' + y} cx={x} cy={y} r="3.2" fill="var(--surface)" strokeWidth="2"/>)}
    </>}
    {name === 'jobs' && [32,18,4].map(y => <g key={y} transform={'translate(0 ' + y + ')'}>
      <path fill="var(--surface)" d="m40 0 32 17v5L40 39 8 22v-5Z" />
      <path fill="currentColor" fillOpacity=".11" d="m40 0 32 17L40 34 8 17Z" />
      <path fill="currentColor" fillOpacity=".3" d="m8 17 32 17 32-17v5L40 39 8 22Z" />
    </g>)}
  </svg>
}

export function Totals({ summary }: { summary?: Summary }) {
  return <div className="stats-grid">
    {totals.map(([key, label]) => <a className={'stat-card ' + key} href={'#/' + key} key={key}>
      <span>{label}</span>
      <strong>{number(summary?.counts[key], 0)}</strong>
      <ResourceIcon name={key} />
    </a>)}
  </div>
}

const mainStates = ['completed', 'running', 'failed']
const colors: Record<string, string> = {
  completed: 'var(--plot-success)', running: 'var(--plot)', failed: 'var(--plot-error)',
  queued: 'var(--warning)', pending: 'var(--info)', retrying: 'var(--warning)',
}

export function JobDistribution({ summary }: { summary: Summary }) {
  const total = summary.counts.jobs
  // The API groups by status, so states with no jobs have no entry.
  const counts = summary.job_statuses
  const states = [...mainStates, ...Object.keys(counts).filter(key => !mainStates.includes(key))]
  let offset = 0
  const slices = states.map(state => {
    const count = counts[state] ?? 0
    const start = offset
    offset += count
    return { state, count, start, color: colors[state] ?? 'var(--muted)' }
  })
  return <div className="distribution">
    <div className="ring">
      <svg viewBox="0 0 100 100" fill="none" strokeWidth="9" aria-hidden="true">
        <circle cx="50" cy="50" r="44" stroke="var(--track)" />
        {total > 0 && slices.map(({ state, count, start, color }) => count > 0 &&
          <circle key={state} cx="50" cy="50" r="44" pathLength={total} transform="rotate(-90 50 50)"
            stroke={color} strokeDasharray={count + ' ' + total} strokeDashoffset={-start} />)}
      </svg>
      {total < 100000 ? <><strong>{number(total, 0)}</strong><span>Total</span></> : <span>Jobs</span>}
    </div>
    <dl>{slices.map(({ state, count, color }) => <div key={state}>
      <dt><svg width="9" height="9" aria-hidden="true"><circle cx="4.5" cy="4.5" r="4" fill={color} /></svg>
        {titleCase(state)}</dt><dd>{number(count, 0)}</dd>
    </div>)}</dl>
  </div>
}

export function QuickActions({ user }: { user: User }) {
  return <Card title="Quick actions">
    <div className="quick-actions">
      {user.role !== 'viewer' && <>
        <a href="#/evaluation"><Gauge />Evaluate a model or RAG<ArrowUpRight /></a>
        <a href="#/agents"><BrainCircuit />Run an agent team<ArrowUpRight /></a>
      </>}
      <a href="#/datasets"><Database />{user.role === 'viewer' ? 'Browse datasets' : 'Manage datasets'}<ArrowUpRight /></a>
      <a href="#/experiments"><GitCompareArrows />Compare experiments<ArrowUpRight /></a>
    </div>
  </Card>
}
