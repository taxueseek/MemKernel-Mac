"""Thin Python wrapper over native C++ OpenAI-compatible LLM client (`libmemkernel`)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import _native as _N
from .config import LLMConfig, _ENV_O, _ENV_G

OPENCODE_GO_BASE = "https://opencode.ai/inference/go"
BillingViolationError, LLMRequestError = _N.BillingViolationError, _N.LLMRequestError


@dataclass
class LLMResponse:
    content: str; model: str; finish_reason: str = "stop"
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0; completion_tokens: int = 0; reasoning_tokens: int = 0; cached_tokens: int = 0
    billing_source: str = ""; cost: float = 0.0; allowance_usd: float = 0.0
    latency_ms: float = 0.0; from_cache: bool = False; raw_usage: dict = field(default_factory=dict)


def _from_native_resp(r: _N.LLMResponse) -> LLMResponse:
    return LLMResponse(
        str(r.content), str(r.model), str(r.finish_reason),
        json.loads(r.tool_calls_json) if r.tool_calls_json else [],
        int(r.prompt_tokens), int(r.completion_tokens), int(r.reasoning_tokens), int(r.cached_tokens),
        str(r.billing_source), float(r.cost), float(r.allowance_usd), float(r.latency_ms), bool(r.from_cache),
        json.loads(r.raw_usage_json) if r.raw_usage_json else {},
    )


def _extract_json_object(text: str) -> Optional[dict]:
    s = (text or "").strip()
    if not s: return None
    for cand in (s, s[lo:hi + 1] if (lo := s.find("{")) != -1 and (hi := s.rfind("}")) > lo else ""):
        if not cand: continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict): return obj
        except json.JSONDecodeError: pass
    return None


def verify_go_billing(usage: dict) -> tuple[str, float, float]:
    src, cost, allow = _N.verify_go_billing_json(json.dumps(usage if isinstance(usage, dict) else {}))
    return str(src), float(cost), float(allow)


def _make_opts(model, max_tokens, temperature, session_id, reasoning_effort, use_cache, tag) -> _N.ChatRequestOptions:
    o = _N.ChatRequestOptions(); o.max_tokens, o.temperature, o.tag = int(max_tokens), float(temperature), str(tag)
    if model: o.model = str(model)
    if session_id: o.session_id = str(session_id)
    if reasoning_effort is not None: o.reasoning_effort = str(reasoning_effort)
    if use_cache is not None: o.use_cache = bool(use_cache)
    return o


class OpenAICompatibleClient:
    def __init__(self, *, base_url: str = "https://api.openai.com/v1", model: str = "deepseek-flash",
                 api_key: Optional[str] = None, api_key_env: str = _ENV_O, reasoning_effort: Optional[str] = None,
                 json_schema_mode: str = "strict", extra_headers: Optional[dict[str, str]] = None, user_agent: str = "memkernel/0.1",
                 cache_dir: Optional[Path | str] = ".memkernel_cache/llm", audit_path: Optional[Path | str] = ".memkernel_cache/llm_audit.jsonl",
                 use_cache: bool = False, timeout_s: float = 90.0, max_retries: int = 4, min_interval_s: float = 0.02,
                 default_session_id: str = "memkernel-default", usage_url: Optional[str] = None,
                 enforce_go_billing: bool = False, override_fn: Optional[Callable] = None):
        self.base_url, self.model, self.reasoning_effort, self.json_schema_mode = base_url.rstrip("/"), model, reasoning_effort, json_schema_mode
        self.cache_dir, self.audit_path = (Path(cache_dir) if cache_dir else None), (Path(audit_path) if audit_path else None)
        self.use_cache, self.enforce_go_billing, self.usage_url = bool(use_cache), bool(enforce_go_billing), usage_url

        nc = _N.LLMConfig()
        nc.base_url, nc.model = self.base_url, model
        nc.api_key = "" if api_key is None else str(api_key)
        nc.api_key_env = api_key_env
        if reasoning_effort is not None: nc.reasoning_effort = str(reasoning_effort)
        nc.json_schema_mode, nc.extra_headers, nc.user_agent = json_schema_mode, dict(extra_headers or {}), user_agent
        nc.cache_dir, nc.audit_path, nc.use_cache = "" if cache_dir is None else str(cache_dir), "" if audit_path is None else str(audit_path), bool(use_cache)
        nc.timeout_s, nc.max_retries, nc.min_interval_s = float(timeout_s), int(max_retries), float(min_interval_s)
        nc.default_session_id, nc.usage_url, nc.enforce_go_billing = default_session_id, "" if usage_url is None else str(usage_url), bool(enforce_go_billing)
        self._native = _N.LLMClient(nc, override_fn=override_fn)
        self.chat_url = str(self._native.chat_url)

    @staticmethod
    def _cache_key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def get_usage(self) -> dict: return json.loads(self._native.get_usage_json())

    def chat(self, messages: list[dict[str, Any]], *, model: Optional[str] = None, max_tokens: int = 512,
             temperature: float = 0.0, response_format: Optional[dict] = None, tools: Optional[list[dict]] = None,
             tool_choice: Any = None, session_id: Optional[str] = None, reasoning_effort: Optional[str] = None,
             use_cache: Optional[bool] = None, tag: str = "") -> LLMResponse:
        opts = _make_opts(model, max_tokens, temperature, session_id, reasoning_effort, use_cache, tag)
        j = lambda x: json.dumps(x, ensure_ascii=False) if x is not None else ""
        return _from_native_resp(self._native.chat_json_str(json.dumps(messages, ensure_ascii=False), opts, j(response_format), j(tools), j(tool_choice)))

    def chat_stream(self, messages: list[dict[str, Any]], on_delta: Optional[Callable[[str], None]] = None, *,
                    model: Optional[str] = None, max_tokens: int = 512, temperature: float = 0.0,
                    session_id: Optional[str] = None, reasoning_effort: Optional[str] = None,
                    use_cache: Optional[bool] = None, tag: str = "") -> LLMResponse:
        opts = _make_opts(model, max_tokens, temperature, session_id, reasoning_effort, use_cache, tag)
        return _from_native_resp(self._native.chat_stream(json.dumps(messages, ensure_ascii=False), on_delta, opts))

    def chat_json(self, messages: list[dict[str, Any]], schema_name: str, schema: dict, *, model: Optional[str] = None,
                  max_tokens: int = 1024, temperature: float = 0.0, session_id: Optional[str] = None,
                  use_cache: Optional[bool] = None, tag: str = "json_op") -> tuple[Optional[dict], LLMResponse]:
        opts = _make_opts(model, max_tokens, temperature, session_id, None, use_cache, tag)
        obj_s, resp = self._native.chat_structured(json.dumps(messages, ensure_ascii=False), str(schema_name), json.dumps(schema, ensure_ascii=False), opts)
        return (json.loads(obj_s) if obj_s is not None else None), _from_native_resp(resp)

    def stats(self) -> dict: return json.loads(self._native.stats_json())
    @property
    def n_live_calls(self) -> int: return int(self.stats()["n_live_calls"])
    @property
    def n_cache_hits(self) -> int: return int(self.stats()["n_cache_hits"])


class OpenCodeGoClient(OpenAICompatibleClient):
    def __init__(self, model: str = "deepseek-v4.1-flash", *, chat_url: str = f"{OPENCODE_GO_BASE}/openai/v1/chat/completions",
                 usage_url: str = f"{OPENCODE_GO_BASE}/v1/usage", api_key: Optional[str] = None,
                 reasoning_effort: Optional[str] = "none", **kwargs):
        super().__init__(base_url=chat_url, model=model, api_key=api_key, api_key_env=_ENV_G,
                         reasoning_effort=reasoning_effort, usage_url=usage_url, enforce_go_billing=True, **kwargs)


class MockLLMBackend:
    def __init__(self, handler: Optional[Callable[[list[dict], dict], Any]] = None, responses: Optional[list[Any]] = None, model: str = "mock-llm"):
        self.handler, self.queue, self.model = handler, list(responses or []), model
        self.calls: list[dict] = []; self.n_live_calls = self.n_cache_hits = 0
        nc = _N.LLMConfig(); nc.provider, nc.base_url, nc.model, nc.use_cache, nc.audit_path = "mock", "http://127.0.0.1:1/mock", model, False, ""
        self._native = _N.LLMClient(nc, override_fn=self._native_override)

    def _native_override(self, payload_str: str, _ck: str, tag: str) -> _N.LLMResponse:
        p = json.loads(payload_str)
        kw: dict[str, Any] = {"model": p.get("model") or self.model, "max_tokens": p.get("max_tokens", 512), "temperature": p.get("temperature", 0.0), "tag": tag}
        if isinstance(rf := p.get("response_format"), dict) and isinstance(js := rf.get("json_schema"), dict):
            kw["schema_name"], kw["schema"] = js.get("name", ""), js.get("schema", {})
        for k in ("tools", "tool_choice", "reasoning_effort"):
            if k in p: kw[k] = p[k]
        r = self.chat(p.get("messages") or [], **kw)
        nr = _N.LLMResponse()
        for f in ("content", "model", "finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens",
                  "cached_tokens", "billing_source", "cost", "allowance_usd", "latency_ms", "from_cache"):
            setattr(nr, f, getattr(r, f))
        return nr

    def chat(self, messages: list[dict], **kwargs) -> LLMResponse:
        self.calls.append({"messages": messages, **kwargs}); self.n_live_calls += 1
        out = self.queue.pop(0) if self.queue else (self.handler(messages, kwargs) if self.handler else "ok")
        if isinstance(out, LLMResponse): return out
        txt = json.dumps(out, ensure_ascii=False) if isinstance(out, dict) else str(out)
        return LLMResponse(txt, kwargs.get("model") or self.model, prompt_tokens=sum(len(str(m.get("content", ""))) for m in messages) // 3,
                           completion_tokens=max(1, len(txt) // 3), billing_source="mock", latency_ms=1.0)

    def chat_stream(self, messages: list[dict], on_delta: Optional[Callable[[str], None]] = None, **kwargs) -> LLMResponse:
        resp = self.chat(messages, **kwargs)
        if on_delta and resp.content: on_delta(resp.content)
        return resp

    def chat_json(self, messages: list[dict], schema_name: str, schema: dict, **kwargs) -> tuple[Optional[dict], LLMResponse]:
        resp = self.chat(messages, schema_name=schema_name, schema=schema, **kwargs)
        return _extract_json_object(resp.content), resp

    def get_usage(self) -> dict: return {"usage": {"mode": "mock"}}
    def stats(self) -> dict: return {"model": self.model, "n_live_calls": self.n_live_calls, "n_cache_hits": 0, "total_cost_usd": 0.0}


def build_llm_client(cfg: LLMConfig, *, mock_handler: Optional[Callable] = None):
    prov = (cfg.provider or "openai_compatible").lower()
    if prov == "mock":
        return MockLLMBackend(handler=mock_handler, model=cfg.model or "mock-llm")
    common = dict(api_key=cfg.api_key, reasoning_effort=cfg.reasoning_effort, json_schema_mode=cfg.json_schema_mode,
                  extra_headers=cfg.extra_headers, user_agent=cfg.user_agent, cache_dir=cfg.cache_dir,
                  audit_path=cfg.audit_path, use_cache=cfg.use_cache, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries,
                  min_interval_s=cfg.min_interval_s, default_session_id=cfg.default_session_id)
    if prov == "opencode_go" or cfg.enforce_go_billing:
        cu = cfg.base_url if cfg.base_url.endswith("/chat/completions") else f"{cfg.base_url.rstrip('/')}/chat/completions"
        return OpenCodeGoClient(model=cfg.model, chat_url=cu, usage_url=cfg.usage_url or f"{OPENCODE_GO_BASE}/v1/usage", **common)
    return OpenAICompatibleClient(base_url=cfg.base_url, model=cfg.model, api_key_env=cfg.api_key_env,
                                  usage_url=cfg.usage_url, enforce_go_billing=False, **common)
