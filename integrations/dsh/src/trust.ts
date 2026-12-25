/** Decides which messages were written by the human. Only those may be stored as [U]. */

import type { Context } from '@deepseek-ai/cordis'
import type { UserMessage } from '@deepseek-ai/dsh-llm'
import type { SessionHeader } from '@deepseek-ai/dsh-session'

/**
 * How this dsh process receives prompts:
 * - `web`: the browser UI marks what the person sent with an `rpcId`. A bare
 *   `user` message in the same process comes from a plugin or an automatic step.
 * - `client`: another program sends the prompts (SDK, ACP), or an agent started
 *   dsh from its shell tool. dsh cannot tell whether a person wrote them.
 * - `local`: the person at the terminal, e.g. `dsh headless "..."`.
 */
export type PromptHost = 'web' | 'client' | 'local'

const CLIENT_SERVICES = ['sdkAppStartup', 'sdkSessionActivation', 'acpAppStartup']

export function promptHost(ctx: Context, env: NodeJS.ProcessEnv = process.env): PromptHost {
  if (env['DSH_SHELL'] === '1' || CLIENT_SERVICES.some(service => ctx.get(service, false) !== undefined)) return 'client'
  return ctx.get('sessionController', false) !== undefined ? 'web' : 'local'
}

export function isHumanMessage(
  message: UserMessage, header: SessionHeader, host: PromptHost, trustClientPrompts: boolean,
): boolean {
  // A subagent's prompts are written by its parent model, whatever they claim.
  if (header.origin === 'subagent' || (header.delegationDepth ?? 0) > 0) return false
  const source: object = message.source
  if (message.source.kind !== 'user') return false
  if ('principal' in source && source.principal !== undefined) return false // someone other than the owner
  if (host === 'web') return 'rpcId' in source && typeof source.rpcId === 'string'
  return host === 'local' || trustClientPrompts
}
