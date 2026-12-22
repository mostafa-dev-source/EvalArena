export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message) }
}

export type User = { id: string; email: string; role: 'admin' | 'engineer' | 'viewer'; active: boolean }
export type Page<T> = { items: T[]; total: number }
export type JobType = 'worker_health' | 'classical_training' | 'neural_training' | 'llm_fine_tuning' | 'rag_evaluation' | 'agent_execution'
export type Job = {
  id: string; job_type: JobType; status: string; priority: number; progress: number
  attempt_count: number; max_retries: number; experiment_id: string | null; agent_run_id: string | null
  cancellation_requested: boolean; error_message: string | null; created_at: string
  queued_at: string | null; started_at: string | null; heartbeat_at: string | null; finished_at: string | null
}
export type Metrics = Record<string, unknown>
export type JobPage = { items: Job[]; has_more: boolean }
export type Experiment = {
  experiment_id: string; model: string; dataset: string | null; status: string; experiment_type: string
  accuracy: number | null; training_time: number | null; timestamp: string
  model_version_id?: string; evaluation_protocol?: string; dataset_version_id?: string; parameters?: Metrics
}
export type System = { api: boolean; postgresql: boolean; redis: boolean; workers: number | null; queue_depth: number | null }

let accessToken: string | undefined
let pendingRefresh: Promise<boolean> | undefined
let expired: () => void = () => {}
const fetchWithCookie = (path: string, options: RequestInit = {}) =>
  fetch('/api/v1' + path, { ...options, credentials: 'same-origin' })

export function validationMessage(body: unknown, fallback: string): string {
  if (!body || typeof body !== 'object' || !('detail' in body)) return fallback
  if (typeof body.detail === 'string') return body.detail
  if (Array.isArray(body.detail)) {
    return body.detail.map(item => {
      const field = Array.isArray(item.loc) ? item.loc.slice(1).join('.') : ''
      return field ? field + ' — ' + item.msg : item.msg
    }).join(' · ')
  }
  return fallback
}

async function checked<T>(response: Response): Promise<T> {
  if (response.status === 204) return undefined as T
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new ApiError(response.status, validationMessage(body, response.statusText || 'Request failed'))
  return body as T
}

async function rotate(): Promise<boolean> {
  const request = async () => {
    const result = await fetchWithCookie('/auth/refresh', { method: 'POST' })
    if (!result.ok) return false
    accessToken = (await checked<{ access_token: string }>(result)).access_token
    return true
  }
  return typeof navigator !== 'undefined' && navigator.locks
    ? navigator.locks.request('evalarena-refresh', request) : request()
}

export function refreshSession(): Promise<boolean> {
  pendingRefresh ??= rotate().finally(() => { pendingRefresh = undefined })
  return pendingRefresh
}

export function onExpired(callback: () => void): void { expired = callback }

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const send = () => {
    const headers = new Headers(init.headers)
    if (accessToken) headers.set('Authorization', 'Bearer ' + accessToken)
    if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
    return fetchWithCookie(path, { ...init, headers })
  }
  let response = await send()
  if (response.status === 401) {
    if (await refreshSession()) response = await send()
    if (response.status === 401) {
      accessToken = undefined
      expired()
    }
  }
  return checked<T>(response)
}

export async function login(email: string, password: string, register: boolean): Promise<User> {
  const options = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ email, password }) }
  if (register) await checked(await fetchWithCookie('/auth/register', options))
  const tokens = await checked<{ access_token: string }>(await fetchWithCookie('/auth/login', options))
  accessToken = tokens.access_token
  return api<User>('/auth/me')
}

export async function logout(): Promise<void> {
  await checked(await fetchWithCookie('/auth/logout', { method: 'POST' }))
  accessToken = undefined
  expired()
}

export const post = <T,>(path: string, body?: unknown) =>
  api<T>(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) })
export const submitJob = (job_type: JobType, configuration: Metrics, priority = 5, max_retries?: number) =>
  api<Job>('/jobs', { method: 'POST', headers: { 'Idempotency-Key': crypto.randomUUID() },
    body: JSON.stringify({ job_type, configuration, priority, max_retries }) })
