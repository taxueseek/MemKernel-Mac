"""Tests for unified MemKernelConfig (configurable capacities, presets, JSON roundtrip, env overrides)."""
from __future__ import annotations

from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig, StoreConfig


def test_capacity_scaling_and_min_bound():
    for kb in (32, 64, 128, 256, 512, 1024, 4096):
        sc = StoreConfig(capacity_kb=kb)
        assert sc.capacity_bytes == kb * 1024
        assert sc.tx_bytes is not None and sc.tx_bytes >= 2816

    with pytest.raises(ValueError):
        StoreConfig(capacity_kb=16)


def test_presets_and_json_roundtrip(tmp_path: Path):
    for prov in ("openai_compatible", "deepseek", "llama_cpp", "vllm", "opencode_go", "mock"):
        cfg = MemKernelConfig.from_preset(256, provider=prov)
        assert cfg.store.capacity_kb == 256
        out = tmp_path / f"{prov}.json"
        cfg.to_file(out)
        loaded = MemKernelConfig.from_file(out)
        assert loaded.store.capacity_kb == 256
        assert loaded.llm.provider == prov
        assert loaded.session.window_k == cfg.session.window_k


def test_repo_config_presets_load_cleanly():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(cfg_dir.glob("*.json"))
    assert len(files) >= 4
    for f in files:
        cfg = MemKernelConfig.from_file(f)
        assert cfg.store.capacity_kb >= 32


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MEMKERNEL_CAPACITY_KB", "512")
    monkeypatch.setenv("MEMKERNEL_MODEL", "custom-local-70b")
    monkeypatch.setenv("MEMKERNEL_WINDOW_K", "6")
    monkeypatch.setenv("MEMKERNEL_RETRIEVAL_BACKEND", "cpu_hash")
    cfg = MemKernelConfig.from_preset(128).apply_env_overrides()
    assert cfg.store.capacity_kb == 512
    assert cfg.llm.model == "custom-local-70b"
    assert cfg.session.window_k == 6
    assert cfg.retrieval.backend == "cpu_hash"


def test_deepseek_settings_match_what_its_api_accepts():
    root = Path(__file__).resolve().parents[1]
    for cfg in (
        MemKernelConfig.from_preset(128, provider="deepseek"),
        MemKernelConfig.from_file(root / "configs/default_128kb.json"),
        MemKernelConfig.from_file(root / "configs/mac_metal_128kb.json"),
    ):
        assert cfg.llm.base_url == "https://api.deepseek.com/v1"
        assert cfg.llm.model == "deepseek-flash"
        assert cfg.llm.json_schema_mode == "json_object"
        assert cfg.llm.reasoning_effort == "none"


def test_load_default_prefers_mac_preset_and_env_config(monkeypatch, tmp_path: Path):
    import sys

    monkeypatch.delenv("MEMKERNEL_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty_xdg"))
    if sys.platform == "darwin":
        cfg = MemKernelConfig.load_default()
        assert cfg.retrieval.embed_model == "qwen3-embedding-0.6b-q8_0.gguf"
        assert cfg.retrieval.rerank_model == "qwen3-reranker-0.6b-q8_0.gguf"
        assert cfg.store.k_cand == 16
        assert cfg.store.read_token_budget == 448

    # Explicit provider still routes to that preset instead of mac default
    mock_cfg = MemKernelConfig.load_default(provider="mock")
    assert mock_cfg.llm.provider == "mock"
    assert mock_cfg.retrieval.backend == "cpu_hash"

    # MEMKERNEL_CONFIG overrides default lookup cleanly
    custom = tmp_path / "custom.json"
    MemKernelConfig.from_preset(64, provider="deepseek").to_file(custom)
    monkeypatch.setenv("MEMKERNEL_CONFIG", str(custom))
    env_cfg = MemKernelConfig.load_default()
    assert env_cfg.store.capacity_kb == 64
    assert env_cfg.llm.provider == "deepseek"


def test_xdg_user_sparse_override_and_isolation(monkeypatch, tmp_path: Path):
    import json
    import sys

    xdg = tmp_path / "xdg"
    user_dir = xdg / "memkernel"
    user_dir.mkdir(parents=True)
    (user_dir / "config.json").write_text(
        json.dumps({
            "store": {"capacity_kb": 256},
            "session": {"persona_prompt": "Custom concise engineer."},
        }),
        encoding="utf-8",
    )
    (user_dir / ".env").write_text("MEMKERNEL_WINDOW_K=7\n", encoding="utf-8")

    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv("MEMKERNEL_CONFIG", raising=False)
    monkeypatch.delenv("MEMKERNEL_NO_USER_CONFIG", raising=False)
    monkeypatch.delenv("MEMKERNEL_WINDOW_K", raising=False)

    cfg = MemKernelConfig.load_default().apply_env_overrides()
    assert cfg.store.capacity_kb == 256
    assert cfg.store.capacity_bytes == 256 * 1024
    assert cfg.session.persona_prompt == "Custom concise engineer."
    assert cfg.session.window_k == 7
    if sys.platform == "darwin":
        # Untouched base preset fields stay inherited
        assert cfg.retrieval.embed_model == "qwen3-embedding-0.6b-q8_0.gguf"
        assert cfg.store.k_cand == 16

    # MEMKERNEL_NO_USER_CONFIG=1 disables personal overrides for clean public/benchmark runs
    monkeypatch.setenv("MEMKERNEL_NO_USER_CONFIG", "1")
    clean = MemKernelConfig.load_default()
    assert clean.store.capacity_kb == 128
    assert clean.session.persona_prompt != "Custom concise engineer."
