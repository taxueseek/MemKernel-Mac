/**
 * End-to-end check: real dsh, real `memkernel serve`, fake LLM.
 *
 *   npm run e2e -- --dsh <folder with node_modules/@deepseek-ai/dsh> --python <python with memkernel>
 *
 * It needs pnpm (dsh installs plugins with it) and the embedding models, which are found as usual
 * (MEMKERNEL_MODEL_DIR). Without models set MEMKERNEL_RETRIEVAL_BACKEND=cpu_hash. Everything else
 * lives in a temporary folder: DSH_HOME, the memory data directory, two projects. No API key is used.
 * --keep leaves that folder in place; it holds every captured LLM request in requests.json.
 */

import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

const { values: args } = parseArgs({ options: {
  dsh: { type: 'string' }, python: { type: 'string', default: 'python' }, keep: { type: 'boolean', default: false },
} })
const plugin = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const repo = resolve(plugin, '..', '..')
const dshBin = resolve(args.dsh ?? '.', 'node_modules', '@deepseek-ai', 'dsh')
if (!existsSync(dshBin)) throw new Error('--dsh must name a folder where `npm install @deepseek-ai/dsh` was run')
const dshPackage = JSON.parse(readFileSync(join(dshBin, 'package.json'), 'utf8'))
const dshEntry = join(dshBin, typeof dshPackage.bin === 'string' ? dshPackage.bin : dshPackage.bin.dsh)

const work = realpathSync.native(mkdtempSync(join(tmpdir(), 'memkernel-e2e-')))
const dirs = Object.fromEntries(['home', 'data', 'project', 'other', 'pack'].map(name => [name, join(work, name)]))
for (const dir of Object.values(dirs)) mkdirSync(dir)
for (const dir of [dirs.project, dirs.other]) mkdirSync(join(dir, '.git')) // enough to mark a project root
writeFileSync(join(dirs.project, 'notes.txt'), 'The database host is db-orchid.internal\n')

const FACT = 'The staging port of this project is 7443'
const QUESTION = 'Which staging port does this project use?'

// ---------------------------------------------------------------- fake LLM
const requests = []

/** Stands in for the extraction model: user and tool lines with "... is ..." are facts, questions are not. */
function extract(schema, text) {
  if (schema === 'memkernel_memory_ops') {
    const lines = [...text.matchAll(/\[turn=(\d+)\][^\n]*\[U\] ([^\n]*)/g)].filter(([, , said]) => / is /.test(said))
    return { ops: lines.map(([, turn, said]) => ({
      op: 'ADD', fact: said, src: 'U', owner: 'user', tier: 'durable', entities: ['project'], target_ids: [], turn_indices: [Number(turn)],
    })) }
  }
  const found = /The database host is \S+/.exec(text)
  return { ops: found ? [{ fact: found[0], entities: ['database'] }] : [] }
}

/** Stands in for the agent's model: it can only answer from what the request contains. */
function chat(body) {
  const last = body.messages.at(-1)
  const text = JSON.stringify(body.messages)
  if (text.includes('Read notes.txt') && last.role !== 'tool') {
    return { tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'read', arguments: '{"file_path":"notes.txt"}' } }] }
  }
  if (!text.includes(QUESTION)) return { content: 'Understood.' }
  const port = /staging port of this project is (\d+)/.exec(text)?.[1]
  return { content: port ? `It is ${port}.` : 'I do not know.' }
}

const llm = createServer((req, res) => {
  const chunks = []
  req.on('data', chunk => chunks.push(chunk))
  req.on('end', () => {
    const body = JSON.parse(Buffer.concat(chunks).toString() || '{}')
    const schema = body.response_format?.json_schema?.name
    requests.push({ from: schema || !body.stream ? 'memkernel' : 'dsh', schema, messages: body.messages, tools: body.tools?.map(tool => tool.function?.name) })
    if (schema || !body.stream) {
      const content = JSON.stringify(extract(schema, body.messages.at(-1).content))
      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ id: 'x', object: 'chat.completion', model: 'fake', choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } }))
      return
    }
    const delta = chat(body)
    const chunk = (choice, extra = {}) => `data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 0, model: 'fake', choices: [choice], ...extra })}\n\n`
    res.setHeader('content-type', 'text/event-stream')
    res.write(chunk({ index: 0, delta: { role: 'assistant', ...delta }, finish_reason: null }))
    res.write(chunk({ index: 0, delta: {}, finish_reason: delta.tool_calls ? 'tool_calls' : 'stop' }, { usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } }))
    res.end('data: [DONE]\n\n')
  })
})

// ---------------------------------------------------------------- processes
const running = new Set()

function start(command, argv, options) {
  const child = spawn(command, argv, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, ...options })
  running.add(child)
  child.out = ''
  child.err = ''
  child.stdout.on('data', data => { child.out += data })
  child.stderr.on('data', data => { child.err += data })
  child.done = new Promise((resolve, reject) => {
    child.on('error', reject)
    child.on('close', (code) => { running.delete(child); resolve(code) })
  })
  return child
}

async function finish(child, what) {
  const timer = setTimeout(() => child.kill(), 240_000)
  const code = await child.done
  clearTimeout(timer)
  if (code !== 0) throw new Error(`${what} ended with ${code}\n${child.out}\n${child.err}`)
  return child
}

// Only what the programs need: no API key or dsh setting of the caller gets in.
const inherited = Object.fromEntries(Object.entries(process.env).filter(([name]) =>
  !/^(dsh_|node_env$|npm_)|api_key|token|secret/i.test(name)))

const dshEnv = {
  ...inherited, DSH_HOME: dirs.home, DSH_TELEMETRY_DISABLED: '1', FAKE_API_KEY: 'fake',
  PATH: [dirname(process.execPath), process.env.PATH].join(delimiter),
}

async function dsh(cwd, ...argv) {
  return finish(start(process.execPath, [dshEntry, ...argv], { cwd, env: dshEnv }), `dsh ${argv[0]}`)
}

async function freePort() {
  const server = createServer()
  await new Promise(done => server.listen(0, '127.0.0.1', done))
  const { port } = server.address()
  await new Promise(done => server.close(done))
  return port
}

async function call(path, body) {
  const token = readFileSync(join(dirs.data, 'token'), 'ascii')
  // node:http, because fetch adds headers that mark a browser
  const { request } = await import('node:http')
  return new Promise((resolve, reject) => {
    const req = request({ host: '127.0.0.1', port: servicePort, path, method: body ? 'POST' : 'GET', headers: { 'authorization': `Bearer ${token}`, 'content-type': 'application/json' } }, (res) => {
      let text = ''
      res.on('data', (data) => { text += data })
      res.on('end', () => { resolve(JSON.parse(text)) })
    })
    req.on('error', reject)
    req.end(body && JSON.stringify(body))
  })
}

async function startService() {
  const child = start(args.python, ['-c', 'import sys; from memkernel.cli import main; sys.exit(main(sys.argv[1:]))',
    'serve', '--port', String(servicePort), '--data-dir', dirs.data], {
    cwd: repo,
    env: { ...inherited, OPENAI_API_KEY: 'fake', MEMKERNEL_BASE_URL: `http://127.0.0.1:${llm.address().port}/v1`, MEMKERNEL_MODEL: 'fake' },
  })
  for (let i = 0; i < 480; i++) {
    if (child.exitCode !== null) throw new Error(`memkernel serve ended\n${child.err}`)
    if (await call('/v1/health').catch(() => undefined)) return child
    await new Promise(done => setTimeout(done, 250))
  }
  throw new Error(`memkernel serve did not start\n${child.err}`)
}

/** Hard stop on Windows, so everything was flushed before. SIGTERM elsewhere. */
async function stopService(child) {
  child.kill()
  await child.done
}

// ---------------------------------------------------------------- checks
let failed = 0

function check(what, ok, detail) {
  if (!ok) failed += 1
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}${detail === undefined ? '' : `\n     ${detail}`}`)
}

/** Run one fresh session and return its output with the requests dsh sent for it. */
async function session(cwd, prompt) {
  const from = requests.length
  const started = Date.now()
  const { out, err } = await dsh(cwd, 'headless', prompt)
  const sent = requests.slice(from).filter(request => request.from === 'dsh' && request.tools)
  return { out: out.trim(), err, sent, seconds: ((Date.now() - started) / 1000).toFixed(1) }
}

const memoryBlock = request => JSON.stringify(request?.messages ?? []).match(/<memkernel-memory>.*?<\/memkernel-memory>/)?.[0]
const warnings = err => err.split('\n').filter(line => line.includes('[memkernel]'))

let servicePort
try {
  await new Promise(done => llm.listen(0, '127.0.0.1', done))
  servicePort = await freePort()
  let service = await startService()

  // Pack and install the way a user would.
  const npm = start('npm', ['pack', '--pack-destination', dirs.pack], { cwd: plugin, shell: true, env: { ...process.env, NODE_ENV: '' } })
  await finish(npm, 'npm pack')
  await dsh(dirs.project, 'plugin', '--profile', 'headless', 'add', join(dirs.pack, readdirSync(dirs.pack)[0]))
  writeFileSync(join(dirs.home, 'profiles', 'headless', 'cordis.patch.yml'), JSON.stringify([
    { id: 'llm-pi-ai', config: { providers: { fake: { apiKeyEnv: 'FAKE_API_KEY', api: 'openai-completions', baseURL: `http://127.0.0.1:${llm.address().port}/v1`, models: [{ id: 'fake' }] } } } },
    { id: 'agent-default-model', config: { provider: 'fake', model: 'fake' } },
    { id: 'memkernel', config: { port: servicePort, dataDir: dirs.data } },
  ], undefined, 2))
  console.log(`dsh ${dshPackage.version}, node ${process.version}, work folder ${work}\n`)

  const a = await session(dirs.project, FACT)
  const tool = await session(dirs.project, 'Read notes.txt')
  check('the tool ran', tool.sent.some(request => request.messages.some(message => message.role === 'tool')))
  const state = await call('/v1/flush', { project: dirs.project })
  const { items } = await call('/v1/state', { project: dirs.project, items: true })
  check('session A: the fact is stored as [U]', items.some(item => item.src === 'U' && item.text.includes('7443')))
  check('tool output is stored as [T] only', items.some(item => item.text.includes('db-orchid')) && items.every(item => !item.text.includes('db-orchid') || item.src === 'T'),
    items.map(item => `[${item.src}] ${item.text}`).join(' | '))
  check('nothing failed or is still queued', state.ok && state.pending === 0 && !state.last_error, state.last_error ?? undefined)

  const b = await session(dirs.project, QUESTION)
  check('session B: the recalled fact is in the request to the model', memoryBlock(b.sent[0])?.includes('7443'), memoryBlock(b.sent[0]))
  check('session B: the history does not hold session A', !b.sent[0].messages.some(message => message.role === 'user' && JSON.stringify(message.content).includes(`"${FACT}`)))
  check('session B: the answer uses it', b.out === 'It is 7443.', `${b.out} (${b.seconds} s)`)
  check('the user fact is in the system prompt', b.sent[0].messages.some(message => /system|developer/.test(message.role) && JSON.stringify(message.content).includes('7443')))
  check('the memory_recall tool is offered', b.sent[0].tools.includes('memory_recall'))

  const c = await session(dirs.other, QUESTION)
  check('another project does not see it', c.out === 'I do not know.' && !JSON.stringify(c.sent).includes('7443'), c.out)

  await call('/v1/flush', { project: dirs.project })
  await stopService(service)
  const d = await session(dirs.project, QUESTION)
  check('service stopped: dsh still answers', d.out === 'I do not know.' && memoryBlock(d.sent[0]) === undefined, `${d.out} (${d.seconds} s)`)
  check('service stopped: exactly one warning', warnings(d.err).length === 1, warnings(d.err).join('\n     '))

  service = await startService()
  const e = await session(dirs.project, QUESTION)
  check('service restarted: the fact survived', e.out === 'It is 7443.', e.out)
  check('no warning while the service runs', [a, tool, b, c, e].every(run => warnings(run.err).length === 0))
  await stopService(service)
} catch (error) {
  failed += 1
  console.error(error)
} finally {
  for (const child of running) child.kill()
  llm.close()
  llm.closeAllConnections()
  if (args.keep) {
    writeFileSync(join(work, 'requests.json'), JSON.stringify(requests, undefined, 2))
    console.log(`\nkept ${work}`)
  } else {
    rmSync(work, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 })
  }
}
console.log(failed ? `\n${failed} failed` : '\nall passed')
process.exitCode = failed ? 1 : 0
