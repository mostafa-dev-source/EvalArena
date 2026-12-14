import { describe, expect, it, vi } from 'vitest'
import { ApiError, api, onExpired, validationMessage } from './api'
import { labels } from './labs'
import { canCancel, pct, number } from './ui'
import type { Job } from './api'
import { evaluationStateNotice } from './workspace'

describe('dashboard inputs', () => {
  it('does not render unavailable or failed evaluations as scored values', () => {
    expect(evaluationStateNotice('unavailable')).toContain('no numeric score')
    expect(evaluationStateNotice('failed')).toContain('no numeric result')
    expect(evaluationStateNotice('evaluated')).toBeNull()
  })
  it('parses integer classification labels and rejects malformed or unsafe labels', () => {
    expect(labels('0, 1\n-2')).toEqual([0, 1, -2])
    expect(() => labels('label, 0')).toThrow()
    expect(() => labels('9007199254740992')).toThrow()
  })
  it('uses actual values and preserves missing data as unavailable', () => {
    expect(pct(0)).toBe('0%')
    expect(pct(null)).toBe('—')
    expect(number(null)).toBe('—')
    expect(canCancel({ status: 'running', cancellation_requested: false } as Job)).toBe(true)
    expect(canCancel({ status: 'completed', cancellation_requested: false } as Job)).toBe(false)
  })
  it('formats sanitized server validation details', () => {
    expect(validationMessage({ detail: [{ loc: ['body', 'epochs'], msg: 'Value too small' }] }, 'Invalid'))
      .toBe('epochs — Value too small')
  })
})

describe('session handling', () => {
  it('returns a typed error and clears the session when the refresh is refused', async () => {
    const fetch = vi.fn().mockImplementation(() => Promise.resolve(
      new Response(JSON.stringify({ detail: 'Authentication required' }), { status: 401 }),
    ))
    vi.stubGlobal('fetch', fetch)
    const expired = vi.fn()
    onExpired(expired)
    try {
      await expect(api('/jobs')).rejects.toBeInstanceOf(ApiError)
      expect(expired).toHaveBeenCalledOnce()
      expect(fetch).toHaveBeenCalledTimes(2)
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
