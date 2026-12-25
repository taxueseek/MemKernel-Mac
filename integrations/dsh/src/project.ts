/** Which memory a session uses: one per git repository, or per directory outside of git. */

import { readFileSync, realpathSync, statSync } from 'node:fs'
import { basename, dirname, resolve } from 'node:path'

function canonical(path: string): string {
  try {
    return realpathSync.native(path)
  } catch {
    return resolve(path)
  }
}

/**
 * Main checkout of a linked git worktree, so that worktrees share one memory.
 * The link must be confirmed by the main repository. Otherwise a `.git` file in
 * downloaded code could point at another project and read its memory.
 */
function mainCheckout(root: string): string | undefined {
  try {
    const link = /^gitdir: (.+)$/m.exec(readFileSync(resolve(root, '.git'), 'utf8'))?.[1]?.trim()
    if (!link) return undefined
    const worktreeDir = resolve(root, link)
    const back = resolve(worktreeDir, readFileSync(resolve(worktreeDir, 'gitdir'), 'utf8').trim())
    if (canonical(back) !== canonical(resolve(root, '.git'))) return undefined
    const commonDir = resolve(worktreeDir, readFileSync(resolve(worktreeDir, 'commondir'), 'utf8').trim())
    return basename(commonDir) === '.git' ? canonical(dirname(commonDir)) : undefined
  } catch {
    return undefined // a submodule, or a stale link: the directory is its own project
  }
}

/** Absolute root directory that identifies the project of `cwd`. */
export function projectRoot(cwd: string): string {
  const start = canonical(cwd)
  for (let dir = start; ; dir = dirname(dir)) {
    const git = statSync(resolve(dir, '.git'), { throwIfNoEntry: false })
    if (git?.isDirectory()) return dir
    if (git?.isFile()) return mainCheckout(dir) ?? dir
    if (dirname(dir) === dir) return start
  }
}
