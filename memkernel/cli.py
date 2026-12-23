"""Command-line interface for MemKernel (`memkernel`)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from . import common as C
from .config import MemKernelConfig
from .serve import add_arguments as add_serve_arguments, run as _cmd_serve
from .session import MemKernelSession
from .store import compute_layout
from .webui import main as webui_main


def _cmd_layout(args) -> int:
    print(f"{'Cap KB':>7} | {'Layout B':>9} | {'Tx B':>6} | {'Pages(P)':>8} | {'Idx(I)':>6} | {'Items(M)':>8} | {'Ents(E)':>7} | {'Edges(G)':>8} | {'~Fact Tok':>9}")
    print("-" * 92)
    for kb in args.kb:
        L = compute_layout(capacity_bytes=kb * 1024)
        print(f"{kb:>7} | {L.layout_bytes:>9} | {L.tx_bytes:>6} | {L.P:>8} | {L.I:>6} | {L.M:>8} | {L.E:>7} | {L.G:>8} | {L.P * L.page_tokens:>9}")
    return 0


def _cmd_audit(_args) -> int:
    rep = C.audit_elegance()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["ok"] else 1


def _cmd_chat(args) -> int:
    cfg = MemKernelConfig.load_default(args.config, capacity_kb=args.capacity_kb, provider=args.provider).apply_env_overrides()
    if args.model: cfg.llm.model = cfg.session.model = args.model
    if args.window_k is not None: cfg.session.window_k = args.window_k

    sess = MemKernelSession.from_config(cfg, lazy_retrieval=(cfg.retrieval.backend != "llama_cpp"))
    if args.load: sess.load(args.load)
    print(f"MemKernel REPL (capacity={cfg.store.capacity_kb} KB, model={cfg.llm.model}, window_k={cfg.session.window_k}). Commands: /sleep /state /brief <task> /save <path> /quit")
    try:
        while True:
            try: line = input("\nYou> ").strip()
            except EOFError: break
            if not line: continue
            if line in ("/quit", "/exit"): break
            if line == "/sleep": print(json.dumps(sess.end_day(), ensure_ascii=False, indent=2)); continue
            if line == "/state":
                st = sess.inspect_state()
                print(json.dumps({"day": st["day"], "turns": st["turns"], "usage": st.get("usage")}, ensure_ascii=False, indent=2)); continue
            if line.startswith("/brief "): print(sess.build_subagent_brief(line[7:].strip()).as_prompt()); continue
            if line.startswith("/save "): p = line[6:].strip(); sess.save(p); print(f"Saved snapshot to {p}"); continue
            res = sess.chat(line)
            print(f"\nAssistant ({res.prompt_tokens} ptok, {res.latency_ms:.0f}ms, recalled={len(res.recalled)})>\n{res.reply}")
    finally:
        if args.save: sess.save(args.save)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="memkernel", description="MemKernel CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_lay = sub.add_parser("layout", help="Inspect exact 5-zone physical byte layout")
    p_lay.add_argument("--kb", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024]); p_lay.set_defaults(func=_cmd_layout)
    sub.add_parser("audit", help="Run AST static elegance audit").set_defaults(func=_cmd_audit)
    for name, hlp in (("chat", "Start interactive terminal chat"), ("ui", "Launch Glass-Box WebUI")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--config", default=None); p.add_argument("--provider", default=None)
        p.add_argument("--capacity-kb", type=int, default=None); p.add_argument("--model", default=None)
        if name == "chat":
            p.add_argument("--window-k", type=int, default=None); p.add_argument("--load", default=None); p.add_argument("--save", default=None)
            p.set_defaults(func=_cmd_chat)
        else:
            p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8847)

    p_srv = sub.add_parser("serve", help="Run the local HTTP memory service (one store per project)")
    add_serve_arguments(p_srv); p_srv.set_defaults(func=_cmd_serve)

    args, rest = ap.parse_known_args(argv)
    if rest and args.cmd == "serve": ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.cmd == "ui":
        ui_args = [x for k, v in (("--config", args.config), ("--provider", args.provider), ("--capacity-kb", args.capacity_kb), ("--model", args.model)) if v is not None for x in (k, str(v))]
        webui_main(ui_args + ["--host", args.host, "--port", str(args.port)] + rest)
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
