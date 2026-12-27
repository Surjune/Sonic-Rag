/** Typed API client. Every request goes through here, never fetch() inline. */

import type {
  AuditResponse,
  ProvidersResponse,
  SpeakResponse,
  CompareResponse,
  HealthResponse,
  Language,
  PreviewResponse,
  QueryResponse,
  StatsResponse,
} from './types'

const BASE = import.meta.env?.VITE_API_BASE ?? ''

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly status: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function parse<T>(response: Response): Promise<T> {
  const text = await response.text()
  let body: unknown
  try {
    body = JSON.parse(text)
  } catch {
    throw new ApiError(text.slice(0, 200) || response.statusText, 'BAD_RESPONSE', response.status)
  }

  // The backend wraps typed failures as { error: { code, message } }. A 400
  // guardrail block is NOT an error: it is a real, expected outcome that the
  // interface renders, so it is passed through as data.
  if (!response.ok) {
    const envelope = body as { error?: { code: string; message: string }; blocked?: boolean }
    if (envelope.blocked) return body as T
    if (envelope.error) {
      throw new ApiError(envelope.error.message, envelope.error.code, response.status)
    }
    throw new ApiError(response.statusText, 'HTTP_ERROR', response.status)
  }
  return body as T
}

// Render sleeps after 15 idle minutes. A page visit or an API action may wake
// it, but we never send periodic keep-alive traffic. Cache a recent check, and
// share the same bounded wake-up sequence between concurrent callers.
const READY_CACHE_MS = 10 * 60_000
const WAKE_LIMIT_MS = 120_000
const PROBE_LIMIT_MS = 15_000

type HealthState = {
  health: HealthResponse | null
  error: string | null
  connecting: boolean
}
let healthState: HealthState = { health: null, error: null, connecting: false }
let lastChecked = -Infinity
let wake: Promise<HealthResponse> | null = null
const listeners = new Set<() => void>()

export function getHealthState(): HealthState {
  return healthState
}

export function subscribeHealth(listener: () => void): () => void {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

function publishHealth(state: HealthState): void {
  healthState = state
  listeners.forEach((listener) => listener())
}

async function probeHealth(timeout: number): Promise<HealthResponse> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeout)
  try {
    const response = await fetch(`${BASE}/health`, {
      signal: controller.signal,
      cache: 'no-store',
    })
    const result = await parse<HealthResponse>(response)
    if (typeof result.index_loaded !== 'boolean') {
      throw new ApiError('Invalid health response', 'BAD_RESPONSE', response.status)
    }
    return result
  } finally {
    clearTimeout(timer)
  }
}

async function wakeBackend(): Promise<HealthResponse> {
  const deadline = Date.now() + WAKE_LIMIT_MS
  let delay = 2000
  do {
    try {
      // A valid degraded health response is a real backend status (e.g. the
      // index could not load). Surface it rather than retrying indefinitely.
      return await probeHealth(Math.min(PROBE_LIMIT_MS, deadline - Date.now()))
    } catch (error) {
      // Do not retry permanent HTTP errors. A Render startup page may be HTML
      // with status 200, or a transient 502/503/504; network errors also retry.
      if (error instanceof ApiError
        && !(error.status === 200 || [502, 503, 504].includes(error.status))) {
        throw error
      }
    }
    const remaining = deadline - Date.now()
    if (remaining <= 0) break
    await new Promise<void>((resolve) => setTimeout(resolve, Math.min(delay, remaining)))
    delay = Math.min(delay * 2, 10_000)
  } while (Date.now() < deadline)

  throw new ApiError('Backend did not respond within 2 minutes. Try again when it is ready.', 'WAKE_TIMEOUT', 503)
}

export function getHealth(force = false): Promise<HealthResponse> {
  if (wake) return wake
  if (!force && healthState.health && Date.now() - lastChecked < READY_CACHE_MS) {
    return Promise.resolve(healthState.health)
  }
  publishHealth({ ...healthState, error: null, connecting: true })
  wake = wakeBackend()
    .then((health) => {
      lastChecked = Date.now()
      publishHealth({ health, error: null, connecting: false })
      return health
    })
    .catch((error: unknown) => {
      lastChecked = -Infinity
      publishHealth({
        health: null,
        error: error instanceof Error ? error.message : 'Backend unreachable',
        connecting: false,
      })
      throw error
    })
    .finally(() => { wake = null })
  return wake
}

// Only invoked for real API work. After an idle period, allow the backend to
// wake before sending the request; never automatically replay a POST.
async function apiFetch(url: string, init?: RequestInit): Promise<Response> {
  await getHealth()
  try {
    const response = await fetch(url, init)
    if ([502, 503, 504].includes(response.status)) lastChecked = -Infinity
    return response
  } catch (error) {
    lastChecked = -Infinity
    throw error
  }
}

export async function getAudit(limit = 50): Promise<AuditResponse> {
  return parse<AuditResponse>(await apiFetch(`${BASE}/api/audit?limit=${limit}`))
}

export async function getStats(): Promise<StatsResponse> {
  return parse<StatsResponse>(await apiFetch(`${BASE}/api/stats`))
}

export async function postQuery(
  query: string,
  options: {
    language?: Language | null
    topK?: number
    generate?: boolean
    useTools?: boolean
    provider?: string | null
  } = {},
): Promise<QueryResponse> {
  const response = await apiFetch(`${BASE}/api/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      language: options.language ?? null,
      top_k: options.topK ?? 5,
      generate: options.generate ?? true,
      use_tools: options.useTools ?? false,
      provider: options.provider ?? null,
    }),
  })
  return parse<QueryResponse>(response)
}

export async function previewChunking(
  text: string,
  lang = 'en',
): Promise<PreviewResponse> {
  const response = await apiFetch(`${BASE}/api/chunking/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, lang }),
  })
  return parse<PreviewResponse>(response)
}

export async function getChunkingComparison(): Promise<CompareResponse> {
  return parse<CompareResponse>(await apiFetch(`${BASE}/api/chunking/compare`))
}

export async function postVoice(
  audio: Blob,
  options: { language?: Language | null; topK?: number; provider?: string | null } = {},
): Promise<QueryResponse> {
  const form = new FormData()
  form.append('file', audio, 'recording.wav')
  if (options.language) form.append('language', options.language)
  form.append('top_k', String(options.topK ?? 5))
  if (options.provider) form.append('provider', options.provider)
  return parse<QueryResponse>(await apiFetch(`${BASE}/api/voice`, { method: 'POST', body: form }))
}

interface SseHandlers {
  onMeta?: (data: QueryResponse) => void
  onTranscript?: (data: QueryResponse) => void
  onToken?: (piece: string) => void
  onBlocked?: (data: QueryResponse) => void
  onDone?: (data: {
    latency: QueryResponse['latency']
    grounded: boolean
    model_refused: boolean
  }) => void
  onError?: (error: { code: string; message: string }) => void
}

/** Read an SSE body and dispatch each frame. Shared by the text and voice streams. */
async function consumeSse(response: Response, handlers: SseHandlers): Promise<void> {
  if (!response.body) throw new ApiError('No response stream', 'NO_STREAM', response.status)

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    // Frames are separated by a blank line; a partial frame stays buffered.
    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''

    for (const frame of frames) {
      let event = 'message'
      let data = ''
      for (const line of frame.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) data += line.slice(5).trim()
      }
      if (!data) continue

      let parsed: unknown
      try {
        parsed = JSON.parse(data)
      } catch {
        continue
      }

      switch (event) {
        case 'transcript':
          handlers.onTranscript?.(parsed as QueryResponse)
          break
        case 'meta':
          handlers.onMeta?.(parsed as QueryResponse)
          break
        case 'token':
          handlers.onToken?.((parsed as { t: string }).t)
          break
        case 'blocked':
          handlers.onBlocked?.(parsed as QueryResponse)
          break
        case 'done':
          handlers.onDone?.(
            parsed as { latency: QueryResponse['latency']; grounded: boolean; model_refused: boolean },
          )
          break
        case 'error':
          handlers.onError?.(parsed as { code: string; message: string })
          break
      }
    }
  }
}

/**
 * Streaming voice query.
 *
 * The transcript arrives long before the answer, so the user sees their own
 * words while retrieval and generation are still running -- measured at 405ms
 * against 1588ms for the blocking endpoint.
 */
export async function streamVoice(
  audio: Blob,
  handlers: SseHandlers,
  options: { language?: Language | null; topK?: number; provider?: string | null } = {},
): Promise<void> {
  const form = new FormData()
  form.append('file', audio, 'recording.wav')
  if (options.language) form.append('language', options.language)
  form.append('top_k', String(options.topK ?? 5))
  if (options.provider) form.append('provider', options.provider)

  await consumeSse(
    await apiFetch(`${BASE}/api/voice/stream`, { method: 'POST', body: form }),
    handlers,
  )
}

/** Streaming query. Callbacks fire as server-sent events arrive. */
export async function streamQuery(
  query: string,
  handlers: SseHandlers,
  options: { language?: Language | null; topK?: number; provider?: string | null } = {},
): Promise<void> {
  await consumeSse(
    await apiFetch(`${BASE}/api/query/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        language: options.language ?? null,
        top_k: options.topK ?? 5,
        provider: options.provider ?? null,
      }),
    }),
    handlers,
  )
}

/** Which generation backends this deployment can actually reach right now. */
export async function getProviders(): Promise<ProvidersResponse> {
  return parse<ProvidersResponse>(await apiFetch(`${BASE}/api/providers`))
}

/**
 * Synthesize an answer as speech.
 *
 * Called only when the user wants audio, never automatically for typed input:
 * it costs a round trip and Sarvam quota, and most answers are read rather
 * than played.
 */
export async function speak(text: string, language: Language): Promise<SpeakResponse> {
  const response = await apiFetch(`${BASE}/api/speak`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, language }),
  })
  return parse<SpeakResponse>(response)
}

/** Decode base64 WAV into a playable object URL. */
export function audioUrlFromBase64(base64: string): string {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i)
  return URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }))
}

export interface PullProgress {
  status: string
  total: number
  completed: number
  percent: number | null
}

/**
 * Download the local model, reporting progress as it goes.
 *
 * Two gigabytes behind a button with no feedback is indistinguishable from a
 * hang, so the bytes are streamed back rather than hidden behind a spinner.
 */
export async function pullLocalModel(handlers: {
  onProgress?: (progress: PullProgress) => void
  onDone?: () => void
  onError?: (message: string) => void
}): Promise<void> {
  const response = await apiFetch(`${BASE}/api/providers/pull`, { method: 'POST' })
  if (!response.body) throw new ApiError('No response stream', 'NO_STREAM', response.status)

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const frames = buffer.split('\n\n')
    buffer = frames.pop() ?? ''

    for (const frame of frames) {
      let event = 'message'
      let data = ''
      for (const line of frame.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) data += line.slice(5).trim()
      }
      if (!data) continue
      let parsed: unknown
      try {
        parsed = JSON.parse(data)
      } catch {
        continue
      }
      if (event === 'progress') handlers.onProgress?.(parsed as PullProgress)
      else if (event === 'done') handlers.onDone?.()
      else if (event === 'error') handlers.onError?.((parsed as { message: string }).message)
    }
  }
}
