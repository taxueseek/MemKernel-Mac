"""Command-line interface for MemKernel (`memkernel`)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from . import common as C
from .config import MemKernelConfig, StoreConfig
from .session import MemKernelSession
from .store import compute_layout
from .webui import main as webui_main


def _cmd_layout(args) -> int:
    print(f"{'Cap KB':>7} | {'Layout B':>9} | {'Tx B':>6} | {'Pages(P)':>8} | {'Idx(I)':>6} | {'Items(M)':>8} | {'Ents(E)':>7} | {'Edges(G)':>8} | {'~Fact Tok':>9}")
    print("-" * 92)
    for kb in args.kb:
        L = compute_layout(capacity_bytes=kb * 1024)
        print(
            f"{kb:>7} | {L.layout_bytes:>9} | {L.tx_bytes:>6} | {L.P:>8} | {L.I:>6} | {L.M:>8} | {L.E:>7} | {L.G:>8} | {L.P * L.page_tokens:>9}"
        )
    return 0


def _cmd_audit(args) -> int:
    rep = C.audit_elegance()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep["ok"] else 1


def _cmd_chat(args) -> int:
    cfg = MemKernelConfig.load_default(
        args.config, capacity_kb=args.capacity_kb, provider=args.provider
    )
    cfg.apply_env_overrides()
    if args.model:
        cfg.llm.model = args.model
        cfg.session.model = args.model
    if args.window_k is not None:
        cfg.session.window_k = args.window_k

    sess = MemKernelSession.from_config(cfg, lazy_retrieval=(cfg.retrieval.backend != "llama_cpp"))
    if args.load:
        sess.load(args.load)
    print(
        f"MemKernel REPL (capacity={cfg.store.capacity_kb} KB, model={cfg.llm.model}, "
        f"window_k={cfg.session.window_k}). Commands: /sleep /state /brief <task> /save <path> /quit"
    )
    try:
        while True:
            try:
                line = input("\nYou> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/sleep":
                print(json.dumps(sess.end_day(), ensure_ascii=False, indent=2))
                continue
            if line == "/state":
                st = sess.inspect_state()
                print(json.dumps({"day": st["day"], "turns": st["turns"], "usage": st.get("usage")}, ensure_ascii=False, indent=2))
                continue
            if line.startswith("/brief "):
                brief = sess.build_subagent_brief(line[7:].strip())
                print(brief.as_prompt())
                continue
            if line.startswith("/save "):
                p = line[6:].strip()
                sess.save(p)
                print(f"Saved snapshot to {p}")
                continue
            res = sess.chat(line)
            print(f"\nAssistant ({res.prompt_tokens} ptok, {res.latency_ms:.0f}ms, recalled={len(res.recalled)})>\n{res.reply}")
    finally:
        if args.save:
            sess.save(args.save)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="memkernel", description="MemKernel CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lay = sub.add_parser("layout", help="Inspect exact 5-zone physical byte layout for any capacity (KB)")
    p_lay.add_argument("--kb", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024])
    p_lay.set_defaults(func=_cmd_layout)

    p_aud = sub.add_parser("audit", help="Run AST static elegance audit (re.* <= 15, 0 dynamic hints)")
    p_aud.set_defaults(func=_cmd_audit)

    p_chat = sub.add_parser("chat", help="Start interactive terminal chat session")
    p_chat.add_argument("--config", default=None)
    p_chat.add_argument("--provider", default=None)
    p_chat.add_argument("--capacity-kb", type=int, default=None)
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--window-k", type=int, default=None)
    p_chat.add_argument("--load", default=None, help="Load .npz memory snapshot")
    p_chat.add_argument("--save", default=None, help="Save .npz memory snapshot on exit")
    p_chat.set_defaults(func=_cmd_chat)

    p_ui = sub.add_parser("ui", help="Launch Glass-Box WebUI")
    p_ui.add_argument("--config", default=None)
    p_ui.add_argument("--provider", default=None)
    p_ui.add_argument("--capacity-kb", type=int, default=None)
    p_ui.add_argument("--model", default=None)
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8847)

    args, rest = ap.parse_known_args(argv)
    if args.cmd == "ui":
        ui_args = []
        if args.config:
            ui_args += ["--config", args.config]
        if args.provider:
            ui_args += ["--provider", args.provider]
        if args.capacity_kb is not None:
            ui_args += ["--capacity-kb", str(args.capacity_kb)]
        if args.model:
            ui_args += ["--model", args.model]
        ui_args += ["--host", args.host, "--port", str(args.port)] + rest
        webui_main(ui_args)
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
