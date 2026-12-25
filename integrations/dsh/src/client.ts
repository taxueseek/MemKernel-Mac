/** HTTP client for a `memkernel serve` process on this computer. */

import { readFile } from 'node:fs/promises'
import { request } from 'node:http'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { HarnessError } from '@deepseek-ai/dsh-llm'

/** One recalled memory; `src` is U (said by the user), T (tool output) or A (said by an assistant). */
export interface MemoryItem {
  readonly text: string
  readonly src: string
  readonly superseded: boolean
}

export interface RecallResult {
  readonly items: readonly MemoryItem[]
  /** Lasting facts and rules stated by the user. */
  readonly profile: readonly string[]
  /** The service is up but cannot store new memories. */
  readonly failing: boolean
}

const MAX_RESPONSE_BYTES = 1024 * 1024

/**
 * Data directory of the service, which holds the token file.
 * Same rule as `default_data_dir()` in memkernel/serve.py.
 */
export function defaultDataDir(env: NodeJS.ProcessEnv = process.env, platform: string = process.platform): string {
  const override = env['MEMKERNEL_DATA_DIR']?.trim()
  if (override) return override.replace(/^~(?=$|[\\/])/, homedir())
  if (platform === 'win32') {
    return join(env['LOCALAPPDATA'] || join(homedir(), 'AppData', 'Local'), 'memkernel', 'serve')
  }
  if (platform === 'darwin') return join(homedir(), 'Library', 'Application Support', 'memkernel', 'serve')
  return join(env['XDG_DATA_HOME'] || join(homedir(), '.local', 'share'), 'memkernel', 'serve')
}

function unavailable(message: string, cause?: unknown): HarnessError {
  return new HarnessError(message, 'MEMKERNEL_UNAVAILABLE', { cause })
}

function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter(item => typeof item === 'string') : []
}

export class MemKernelClient {
  private cachedToken: string | undefined

  constructor(private readonly options: { port: number; dataDir: string; timeoutMs: number }) {}

  async recall(project: string, query: string, maxItems: number, signal?: AbortSignal): Promise<RecallResult> {
    const body = await this.post('/v1/recall', { project, query, max_items: maxItems }, signal)
    const rows: unknown[] = Array.isArray(body['items']) ? body['items'] : []
    return {
      items: rows.flatMap((row) => {
        const { text, src, superseded } = (row ?? {}) as Record<string, unknown>
        return typeof text === 'string' && typeof src === 'string' ? [{ text, src, superseded: superseded === true }] : []
      }),
      profile: strings(body['profile']),
      failing: body['failing'] === true,
    }
  }

  async profile(project: string, signal?: AbortSignal): Promise<readonly string[]> {
    return strings((await this.post('/v1/profile', { project }, signal))['profile'])
  }

  async ingestTurn(project: string, user: string, assistant: string): Promise<void> {
    await this.post('/v1/ingest/turn', { project, user, assistant })
  }

  async ingestReport(project: string, task: string, text: string): Promise<void> {
    await this.post('/v1/ingest/report', { project, task, text })
  }

  private async readToken(force: boolean): Promise<string> {
    if (!force && this.cachedToken !== undefined) return this.cachedToken
    const { dataDir } = this.options
    try {
      const token = (await readFile(join(dataDir, 'token'), 'ascii')).trim()
      this.cachedToken = token
      return token
    } catch (error) {
      this.cachedToken = undefined
      throw unavailable(`no MemKernel token in ${dataDir} (start \`memkernel serve\`)`, error)
    }
  }

  /**
   * node:http rather than fetch: the global fetch may be routed through a proxy,
   * and it sends browser headers that the service refuses.
   */
  private async post(
    path: string, body: object, signal?: AbortSignal, retried = false,
  ): Promise<Record<string, unknown>> {
    const { port, timeoutMs } = this.options
    const token = await this.readToken(retried)
    const data = Buffer.from(JSON.stringify(body))
    const deadline = AbortSignal.timeout(timeoutMs)
    return new Promise((resolve, reject) => {
      const fail = (error: Error): void => {
        if (signal?.aborted) reject(error)
        else if (deadline.aborted) reject(unavailable(`MemKernel did not answer within ${timeoutMs} ms`, error))
        else reject(unavailable(`cannot reach MemKernel on 127.0.0.1:${port} (start \`memkernel serve\`)`, error))
      }
      const req = request({
        host: '127.0.0.1', port, path, method: 'POST', agent: false,
        signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
        headers: { 'authorization': `Bearer ${token}`, 'content-type': 'application/json', 'content-length': data.length },
      }, (res) => {
        const chunks: Buffer[] = []
        let size = 0
        res.on('error', fail)
        res.on('data', (chunk: Buffer) => {
          size += chunk.length
          if (size > MAX_RESPONSE_BYTES) res.destroy(new Error('response is too large'))
          else chunks.push(chunk)
        })
        res.on('end', () => {
          if (res.statusCode === 401 && !retried) {
            this.cachedToken = undefined
            this.post(path, body, signal, true).then(resolve, reject)
            return
          }
          if (res.statusCode !== 200) {
            const hint = res.statusCode === 401 ? ' (token mismatch: check dataDir and port)' : ''
            reject(unavailable(`MemKernel answered HTTP ${res.statusCode}${hint}`))
            return
          }
          try {
            const value: unknown = JSON.parse(Buffer.concat(chunks).toString('utf8'))
            if (typeof value !== 'object' || value === null) throw new TypeError('not an object')
            resolve(value as Record<string, unknown>)
          } catch (error) {
            reject(unavailable('MemKernel sent an invalid answer', error))
          }
        })
      })
      req.on('error', fail)
      req.end(data)
    })
  }
}
