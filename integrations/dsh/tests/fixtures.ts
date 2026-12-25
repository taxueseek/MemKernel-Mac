import { mkdtempSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import AgentLoop from '@deepseek-ai/dsh-agent-loop'
import { mountAgentLoopTestDependencies } from '@deepseek-ai/dsh-agent-loop-testkit'
import { createUserMessage, LlmAdapter } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, LlmResolvedModelInfo, MessageSource, StreamChunk, ToolCallId } from '@deepseek-ai/dsh-llm'
import type { SessionHeader, SessionId } from '@deepseek-ai/dsh-session'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { vi } from 'vitest'
import * as plugin from '../src/index.ts'

export function reply(text: string): StreamChunk[] {
  return [
    { type: 'block-start', index: 0, blockType: 'text' },
    { type: 'text-delta', index: 0, text },
    { type: 'block-end', index: 0, block: { type: 'text', text } },
    { type: 'finish', reason: { kind: 'stop' } },
  ]
}

let calls = 0

export function toolCall(name: string, args: object): StreamChunk[] {
  const id = `call-${++calls}` as ToolCallId
  const json = JSON.stringify(args)
  return [
    { type: 'block-start', index: 0, blockType: 'tool-call' },
    { type: 'tool-call-delta', index: 0, id, name, argumentsDelta: json },
    { type: 'block-end', index: 0, block: { type: 'tool-call', id, name, arguments: json } },
    { type: 'finish', reason: { kind: 'tool-calls' } },
  ]
}

/** Answers each model call with the next scripted entry and keeps the requests. */
class ScriptedModel extends LlmAdapter {
  readonly requests: GenerateOptions[] = []

  constructor(private readonly script: StreamChunk[][]) {
    super()
  }

  override resolveModel(provider: string, model: string): Promise<LlmResolvedModelInfo> {
    return Promise.resolve({ provider, id: model, name: model })
  }

  async * stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    this.requests.push(options)
    yield* this.script.shift() ?? reply('ok')
  }
}

export interface Call {
  path: string
  body: Record<string, any>
}

/** A stand-in for `memkernel serve`; `answer` may be replaced by a test. */
export async function fakeService() {
  const log: Call[] = []
  const service = {
    log,
    of: (path: string) => log.filter(call => call.path === path).map(call => call.body),
    items: [] as object[],
    profile: [] as string[],
    failing: false,
    status: 200,
    hang: false,
    port: 0,
    dataDir: mkdtempSync(join(tmpdir(), 'dsh-memkernel-')),
    close: () => new Promise<void>((resolve) => {
      server.close(() => { resolve() })
      server.closeAllConnections()
    }),
  }
  writeFileSync(join(service.dataDir, 'token'), 'secret')
  const server = createServer((req, res) => {
    const chunks: Buffer[] = []
    req.on('data', (chunk: Buffer) => chunks.push(chunk))
    req.on('end', () => {
      log.push({ path: req.url!, body: JSON.parse(Buffer.concat(chunks).toString()) as Record<string, any> })
      if (service.hang) return
      res.statusCode = req.headers.authorization === 'Bearer secret' ? service.status : 401
      res.end(JSON.stringify({ items: service.items, profile: service.profile, failing: service.failing }))
    })
  })
  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', resolve) })
  service.port = (server.address() as AddressInfo).port
  return service
}

export type FakeService = Awaited<ReturnType<typeof fakeService>>

/** A real dsh agent loop with this plugin, a scripted model and one `read` tool. */
export async function harness(service: { port: number; dataDir: string }, script: StreamChunk[][] = [], options: {
  config?: plugin.Config
  toolOutput?: string
} = {}) {
  const ctx = new Context()
  await mountAgentLoopTestDependencies(ctx)
  await ctx.plugin(AgentLoop, {})
  const model = new ScriptedModel(script)
  ctx.llm.registerAdapter(['mock'], model)
  ctx.tools.register(defineTool({
    name: 'read',
    host: 'independent',
    description: 'read',
    parameters: {},
    output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
    execute: () => Promise.resolve(options.toolOutput ?? 'file content'),
  }))
  const warnings: string[] = []
  vi.spyOn(console, 'error').mockImplementation((message: unknown) => { warnings.push(String(message)) })
  const fiber = await ctx.plugin(plugin, { port: service.port, dataDir: service.dataDir, timeoutMs: 300, ...options.config })
  return {
    ctx,
    model,
    warnings,
    /** Unloading the plugin waits for its last write. */
    unload: async () => { await fiber.dispose() },
    agent: (id: string, meta: Pick<SessionHeader, 'cwd'> = {}) =>
      ctx.agentLoop.create(id as SessionId, { provider: 'mock', model: 'mock' }, meta),
  }
}

export async function say(agent: Agent, text: string, source: object = { kind: 'user' }): Promise<void> {
  agent.followup(createUserMessage({ content: [{ type: 'text', text }], source: source as MessageSource }))
  await agent.whenIdle()
}

/** All text of one captured model request, with roles. */
export function shown(request: GenerateOptions | undefined): string {
  return JSON.stringify(request?.messages.map(({ role, content }) => ({ role, content })))
}
