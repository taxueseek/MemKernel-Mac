import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import type { MessageSource } from '@deepseek-ai/dsh-llm'
import type { SessionHeader } from '@deepseek-ai/dsh-session'
import { describe, expect, it } from 'vitest'
import { defaultDataDir } from '../src/client.ts'
import { projectRoot } from '../src/project.ts'
import { isHumanMessage, promptHost } from '../src/trust.ts'
import type { PromptHost } from '../src/trust.ts'

const top = {} as SessionHeader

function human(source: object, host: PromptHost, header = top, trustClientPrompts = false): boolean {
  const message = createUserMessage({ content: [{ type: 'text', text: 'hi' }], source: source as MessageSource })
  return isHumanMessage(message, header, host, trustClientPrompts)
}

describe('who wrote a message', () => {
  it('trusts the person at the terminal and in the browser', () => {
    expect(human({ kind: 'user' }, 'local')).toBe(true)
    expect(human({ kind: 'user', rpcId: 'r1' }, 'web')).toBe(true)
  })

  it('does not trust plugin text in the web host that only claims to be the user', () => {
    expect(human({ kind: 'user' }, 'web')).toBe(false)
  })

  it('does not trust another principal', () => {
    expect(human({ kind: 'user', rpcId: 'r1', principal: { kind: 'guest' } }, 'web')).toBe(false)
  })

  it('does not trust prompts a parent model wrote for its subagent', () => {
    expect(human({ kind: 'user' }, 'local', { origin: 'subagent' } as SessionHeader)).toBe(false)
    expect(human({ kind: 'user', rpcId: 'r1' }, 'web', { delegationDepth: 1 } as SessionHeader)).toBe(false)
  })

  it('trusts SDK and ACP clients only on request', () => {
    expect(human({ kind: 'user' }, 'client')).toBe(false)
    expect(human({ kind: 'user' }, 'client', top, true)).toBe(true)
  })

  it.each(['model', 'tool', 'memkernel', 'schedule', 'subagent', 'latest-reminder', 'something-new'])(
    'does not trust %s messages', (kind) => {
      for (const host of ['web', 'client', 'local'] as const) expect(human({ kind }, host, top, true)).toBe(false)
    },
  )

  it('recognises the host', () => {
    const service = (name?: string): Context => {
      const ctx = new Context()
      if (name) ctx.provide(name, {})
      return ctx
    }
    expect(promptHost(service(), {})).toBe('local')
    expect(promptHost(service('sessionController'), {})).toBe('web')
    expect(promptHost(service('sdkAppStartup'), {})).toBe('client')
    expect(promptHost(service('acpAppStartup'), {})).toBe('client')
    expect(promptHost(service(), { DSH_SHELL: '1' })).toBe('client')
  })
})

describe('project identity', () => {
  const git = (cwd: string, ...args: string[]) =>
    execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args], { cwd, stdio: 'pipe' })
  const temp = () => realpathSync.native(mkdtempSync(join(tmpdir(), 'dsh-memkernel-')))

  it('is the git root, or the directory itself', () => {
    const dir = temp()
    mkdirSync(join(dir, 'a', 'b'), { recursive: true })
    expect(projectRoot(join(dir, 'a', 'b'))).toBe(join(dir, 'a', 'b'))
    git(dir, 'init', '-q')
    expect(projectRoot(join(dir, 'a', 'b'))).toBe(dir)
  })

  it('is shared by linked worktrees, but not claimed by a planted .git file', () => {
    const base = temp()
    const main = join(base, 'main')
    const linked = join(base, 'linked')
    mkdirSync(main)
    git(main, 'init', '-q')
    git(main, 'commit', '-q', '--allow-empty', '-m', 'x')
    git(main, 'worktree', 'add', '-q', linked)
    expect(projectRoot(linked)).toBe(main)

    const evil = join(base, 'evil')
    mkdirSync(evil)
    writeFileSync(join(evil, '.git'), readFileSync(join(linked, '.git')))
    expect(projectRoot(evil)).toBe(evil)
  })
})

it('finds the data directory like the service does', () => {
  expect(defaultDataDir({ MEMKERNEL_DATA_DIR: '/x/y' }, 'linux')).toBe('/x/y')
  expect(defaultDataDir({ LOCALAPPDATA: 'L' }, 'win32')).toBe(join('L', 'memkernel', 'serve'))
  expect(defaultDataDir({ XDG_DATA_HOME: 'X' }, 'linux')).toBe(join('X', 'memkernel', 'serve'))
})
