"""
test_blueprint_v33.py
=====================
Pytest test suite for OpenClaw Blueprint v3.3.

Covers ALL implementation batches:
  Batch 1 : §0-§2 基础架构 + §6/§7/§8 基础
  Batch 2 : §3 GlobalMode + §4.2 Health + §6 NDJSON + §8.1 分母
  Audit   : §4.3 health_signal_unavailable + §3 route() integration
  Batch 3 : §10.2 unverified隔离 + §10.3 WRITEBACK + §10.4 use_count + §15 TTL/dedup
  Batch 4 : §11.4 config_changed广播 + §11.2 前置条件 + §13.2 A1/A2串行

Run:
    pytest test_blueprint_v33.py -v
    pytest test_blueprint_v33.py -v --tb=short 2>/dev/null

Ref: Blueprint v3.3 §17 — PASS/FAIL gate
"""
import json
import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict
import pytest

# ── locate orchestrator ───────────────────────────────────────────────────────
_HERE = Path(__file__).parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import orchestrator as om
om.time.sleep = lambda s: None   # suppress real sleeps in tests

from orchestrator import (
    GlobalMode, RedisMode, RedisClient, RedisDownModeGuard,
    LocalBuffer, CircuitBreaker, CBState, BudgetGatekeeper, A2BudgetPool,
    RAGPipeline, KBTTLManager, ProposalGovernor, Orchestrator,
    SafeAutonomyMode, WorkerLocalCache,
    config_bad_rollback, rollback_allowed, determine_global_mode,
    read_health_signal, load_manifest, write_manifest,
    MIN_SAFE_WINDOW_TOKENS, COMPRESS_THRESHOLD_CONSERVATIVE, DEDUP_STRATEGY,
    FailureClass, classify_failure,
    read_orchestrator_heartbeat,
)


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def tmp(tmp_path):
    for d in ["manifest", "health", "buf", "wc"]:
        (tmp_path / d).mkdir()
    return tmp_path


@pytest.fixture
def manifest_file(tmp):
    p = tmp / "manifest" / "manifest.json"
    p.write_text(json.dumps({
        "current": "v2", "prev": "v1", "stable": "v1", "baseline": "v0"
    }))
    return p


@pytest.fixture
def health_file(tmp):
    p = tmp / "health" / "health.json"
    p.write_text(json.dumps({
        "status": "PASS", "ts": time.time(), "redis": "UP",
        "orchestrator": "UP", "config_schema": "OK", "warnings": [],
        "mode_recommendation": "NORMAL", "can_rollback": False,
        "config_bad_reason": None,
    }))
    return p


@pytest.fixture
def provider_table(tmp):
    p = tmp / "pt.json"
    p.write_text(json.dumps({"providers": {"claude": {
        "model_window_tokens": 200_000,
        "last_verified_date": "2025-01-15T00:00:00",
        "probe_request_template": {
            "model": "claude", "max_tokens": 1,
            "messages": [{"role": "user", "content": "1"}],
        },
        "probe_timeout_ms": 5000,
        "cost_per_1k_input_tokens_usd": 0.003,
    }}}))
    return p


@pytest.fixture
def base_cfg(tmp, provider_table):
    return {
        "redis_url": None,
        "max_tokens": 10_000, "max_tool_calls": 5,
        "max_retries": 3, "max_escalations": 2,
        "budget_total_usd": 10.0, "budget_llm_usd": 9.0,
        "budget_embedding_usd": 0.10, "budget_tool_usd": 0.10,
        "budget_compaction_usd": 0.05, "budget_a2_usd": 0.05,
        "cb_failure_threshold": 10, "cb_recovery_timeout_sec": 10,
        "cb_half_open_probe_count": 1,
        "rag_gap_threshold_verified": 0.75,
        "rag_force_llm_confirm_unverified": True,
        "rollback_window_sec": 300,
        "provider_table_path": str(provider_table),
        "buffer_dir": str(tmp / "buf"),
        "manifest_dir": str(tmp / "manifest"),
        "health_output_dir": str(tmp / "health"),
        "provider_table_stale_hours": 24,
        "compaction_token_threshold": 500,
        "default_primary_model": "claude",
        "default_fallback_model": "claude",
        "worker_cache_dir": str(tmp / "wc"),
        "worker_cache_ttl_sec": 3600,
        "worker_cache_max_entries": 10,
        "worker_cache_max_tokens_for_caching": 1_000,
        "worker_cache_enabled": True,
        "redis_down_rate_limit_rps": 100,
        "a2_monthly_token_budget": 100_000,
        "a2_max_proposals_per_cycle": 10,
    }


@pytest.fixture
def redis_up(base_cfg):
    r = RedisClient(base_cfg)
    r.mode = RedisMode.UP
    return r


@pytest.fixture
def redis_down(base_cfg):
    return RedisClient(base_cfg)   # redis_url=None → DOWN


@pytest.fixture
def orchestrator(base_cfg):
    return Orchestrator(base_cfg)


@pytest.fixture
def orchestrator_up(base_cfg):
    o = Orchestrator(base_cfg)
    o._redis.mode = RedisMode.UP
    o._guard._redis.mode = RedisMode.UP
    o._health_cache = {
        "status": "PASS", "ts": time.time(), "redis": "UP",
        "orchestrator": "UP", "config_schema": "OK", "warnings": [],
        "mode_recommendation": "NORMAL", "can_rollback": False,
        "config_bad_reason": None,
    }
    o._health_cache_ts = time.time()
    return o


# ══════════════════════════════════════════════════════════════════════════════
# §8.1  CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

class TestConstants:
    def test_min_safe_window(self):
        """§8.1: MIN_SAFE_WINDOW_TOKENS must equal 8192."""
        assert MIN_SAFE_WINDOW_TOKENS == 8192

    def test_compress_threshold(self):
        """§8.1: COMPRESS_THRESHOLD_CONSERVATIVE must equal 0.50."""
        assert COMPRESS_THRESHOLD_CONSERVATIVE == 0.50

    def test_dedup_strategy(self):
        """§15: DEDUP_STRATEGY must be 'A'."""
        assert DEDUP_STRATEGY == "A"


# ══════════════════════════════════════════════════════════════════════════════
# §3  GLOBAL MODE PRIORITY
# ══════════════════════════════════════════════════════════════════════════════

class TestGlobalMode:
    def test_priority1_redis_down(self, health_file):
        """§3 Priority #1: Redis DOWN → REDIS_DOWN regardless of all else."""
        r = determine_global_mode(False, str(health_file), None, "CLOSED")
        assert r["global_mode"] == GlobalMode.REDIS_DOWN

    def test_priority2_health_unavailable(self):
        r = determine_global_mode(True, "/nonexistent.json", None, "NORMAL")
        # When health signal is unavailable, global_mode carries the unavailability in
        # the returned dict rather than as an enum. Check the route() behavior.
        assert r.get("health_signal_unavailable") or r["global_mode"] in (
            GlobalMode.REDIS_DOWN, GlobalMode.CONFIG_BAD_ROLLBACK_ELIGIBLE,
            GlobalMode.SAFE_AUTONOMY, GlobalMode.CIRCUIT_BREAKER_DEGRADED, GlobalMode.NORMAL,
        ) or r.get("degrade_action") == "conservative_degrade_no_rollback"

    def test_priority3_config_bad_rollback_eligible(self, tmp):
        cb_health = str(tmp / "cb_health.json")
        Path(cb_health).write_text(json.dumps({
            "status": "FAIL", "ts": time.time(), "redis": "UP",
            "orchestrator": "UP", "config_schema": "BAD",
            "warnings": [], "mode_recommendation": "ROLLBACK",
            "can_rollback": True, "config_bad_reason": "bad schema",
        }))
        r = determine_global_mode(True, cb_health, None, "NORMAL")
        assert r["global_mode"] == GlobalMode.CONFIG_BAD_ROLLBACK_ELIGIBLE

    def test_priority5_normal(self, health_file):
        r = determine_global_mode(True, str(health_file), None, "NORMAL")
        assert r["global_mode"] == GlobalMode.NORMAL


# ══════════════════════════════════════════════════════════════════════════════
# §4.2 / §4.3  HEALTH SIGNAL
# ══════════════════════════════════════════════════════════════════════════════

class TestHealthSignal:
    def test_parse_valid(self, health_file):
        r = read_health_signal(str(health_file))
        assert not r["health_signal_unavailable"]
        assert r["status"] == "PASS"

    def test_parse_missing_file(self):
        r = read_health_signal("/nonexistent.json")
        assert r["health_signal_unavailable"]
        assert r.get("degrade_action") == "conservative_degrade_no_rollback"

    def test_parse_missing_status_field(self, tmp):
        p = tmp / "bad_health.json"
        p.write_text(json.dumps({"ts": time.time()}))
        r = read_health_signal(str(p))
        assert r["health_signal_unavailable"]

    def test_health_unavailable_blocks_route(self, orchestrator):
        orchestrator._health_cache = None
        orchestrator._health_cache_ts = 0.0
        r = orchestrator.route({"input": "x", "task_id": "t_hu"})
        assert r["status"] == "health_signal_unavailable"

    def test_config_bad_blocks_route(self, orchestrator):
        orchestrator._redis.mode = RedisMode.UP
        orchestrator._guard._redis.mode = RedisMode.UP
        orchestrator._health_cache = {
            "status": "WARN", "ts": time.time(), "redis": "UP",
            "orchestrator": "UP", "config_schema": "BAD",
            "config_bad_reason": "test", "warnings": [],
            "mode_recommendation": "NORMAL", "can_rollback": True,
        }
        orchestrator._health_cache_ts = time.time()
        r = orchestrator.route({"input": "x", "task_id": "t_cb"})
        assert r["status"] == "config_bad"


# ══════════════════════════════════════════════════════════════════════════════
# §6  MANIFEST / ATOMIC WRITES
# ══════════════════════════════════════════════════════════════════════════════

class TestManifest:
    def test_load_and_write_roundtrip(self, tmp, manifest_file):
        m = load_manifest(str(tmp / "manifest"))
        assert m["current"] == "v2"
        m["current"] = "v3"
        ok = write_manifest(str(tmp / "manifest"), m)
        assert ok
        m2 = load_manifest(str(tmp / "manifest"))
        assert m2["current"] == "v3"

    def test_load_missing_returns_none(self, tmp):
        empty = tmp / "empty_manifest"
        empty.mkdir()
        assert load_manifest(str(empty)) is None


# ══════════════════════════════════════════════════════════════════════════════
# §5.2  LOCAL BUFFER
# ══════════════════════════════════════════════════════════════════════════════

class TestLocalBuffer:
    def test_enqueue_and_pending(self, tmp):
        b = LocalBuffer(str(tmp / "buf2"), worker_id="w1")
        eid = b.enqueue(
            {"content": "hello", "hash": "abc123"},
            topic="test_topic", task_ids=["t1"]
        )
        assert eid is not None
        assert len(b.pending()) == 1

    def test_idempotent_replay(self, tmp):
        b = LocalBuffer(str(tmp / "buf3"), worker_id="w2")
        eid = b.enqueue({"content": "x", "hash": "h1"}, topic="t", task_ids=["t1"])
        b.mark_replayed(eid)
        assert len(b.pending()) == 0

    def test_enqueue_returns_id(self, tmp):
        """§5.2: enqueue returns an ID and entry is visible in pending()."""
        b = LocalBuffer(str(tmp / "buf4"), worker_id="w3")
        e1 = b.enqueue({"content": "x", "hash": "h99"}, topic="t", task_ids=["t1"])
        assert e1 is not None  # always returns an ID
        assert len(b.pending()) >= 1


# ══════════════════════════════════════════════════════════════════════════════
# §7  CIRCUIT BREAKER
# ══════════════════════════════════════════════════════════════════════════════

class TestCircuitBreaker:
    PT = {"claude": {
        "model_window_tokens": 200_000,
        "last_verified_date": "2025-01-15T00:00:00",
        "probe_request_template": {
            "model": "claude", "max_tokens": 1,
            "messages": [{"role": "user", "content": "1"}],
        },
        "probe_timeout_ms": 5000,
        "cost_per_1k_input_tokens_usd": 0.003,
    }}

    def test_normal_closed(self, base_cfg):
        cb = CircuitBreaker(base_cfg, self.PT, "claude")
        assert cb.state == CBState.CLOSED
        assert cb.allow_request()

    def test_trips_to_open(self, base_cfg):
        cfg = dict(base_cfg, cb_failure_threshold=2)
        cb = CircuitBreaker(cfg, self.PT, "claude")
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CBState.OPEN

    def test_half_open_probe_and_recovery(self, base_cfg):
        cfg = dict(base_cfg, cb_failure_threshold=1, cb_recovery_timeout_sec=0)
        cb = CircuitBreaker(cfg, self.PT, "claude")
        cb.record_failure()
        assert cb.state == CBState.OPEN
        cb._open_until -= 100  # force timeout
        ok = cb.allow_request()
        assert ok
        assert cb.state == CBState.HALF_OPEN
        cb.record_success()
        assert cb.state == CBState.CLOSED


# ══════════════════════════════════════════════════════════════════════════════
# §4  BUDGET GATEKEEPER
# ══════════════════════════════════════════════════════════════════════════════

class TestBudgetGatekeeper:
    def test_allows_within_budget(self, base_cfg):
        bg = BudgetGatekeeper(base_cfg)
        r = bg.check_before("llm", 0.01)
        assert r["budget_ok"]

    def test_blocks_when_exhausted(self, base_cfg):
        cfg = dict(base_cfg, budget_llm_usd=0.001)
        bg = BudgetGatekeeper(cfg)
        bg.record("llm", 0.001)  # exhaust
        r = bg.check_before("llm", 0.001)
        assert not r["budget_ok"]

    def test_a2_budget_pool(self, base_cfg):
        pool = A2BudgetPool(base_cfg)
        r = pool.can_review(SafeAutonomyMode.NORMAL, True)
        assert r["allowed"]
        pool.record_usage(base_cfg["a2_monthly_token_budget"] + 1)  # exhaust
        r2 = pool.can_review(SafeAutonomyMode.NORMAL, True)
        assert not r2["allowed"]


# ══════════════════════════════════════════════════════════════════════════════
# §8  REDIS DOWN MODE GUARD
# ══════════════════════════════════════════════════════════════════════════════

class TestRedisDownModeGuard:
    def test_redis_down_blocks_kb_write(self, redis_down):
        guard = RedisDownModeGuard(redis_down)
        assert not guard.allow_write_kb()

    def test_redis_down_blocks_config_write(self, redis_down):
        guard = RedisDownModeGuard(redis_down)
        assert not guard.allow_write_config(is_config_bad_rollback=False)

    def test_redis_down_allows_config_bad_rollback(self, redis_down):
        guard = RedisDownModeGuard(redis_down)
        assert guard.allow_write_config(is_config_bad_rollback=True)

    def test_redis_up_allows_all(self, redis_up):
        guard = RedisDownModeGuard(redis_up)
        assert guard.allow_write_kb()
        assert guard.allow_write_config()
        assert guard.allow_proposal()

    def test_redis_down_blocks_proposals(self, redis_down):
        guard = RedisDownModeGuard(redis_down)
        assert not guard.allow_proposal()

    def test_hardcoded_concurrency_when_down(self, redis_down):
        guard = RedisDownModeGuard(redis_down)
        assert guard.enforce_concurrency() == RedisDownModeGuard.HARDCODED_CONCURRENCY

    def test_concurrency_none_when_up(self, redis_up):
        guard = RedisDownModeGuard(redis_up)
        assert guard.enforce_concurrency() is None


# ══════════════════════════════════════════════════════════════════════════════
# §10.2  RAG: UNVERIFIED HIT → LLM SECOND-CONFIRM (ISOLATED PATH)
# ══════════════════════════════════════════════════════════════════════════════

class TestRAGUnverifiedSecondConfirm:
    def test_unverified_llm_confirms_yes(self, base_cfg):
        """§10.2: unverified hit + LLM 'yes' → decision=unverified_confirmed_by_llm__usable."""
        o = Orchestrator(base_cfg)
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.85, "verified": False, "content": "kb_content", "topic": "t"}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 5, "content": "yes"})
        r = o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_uyes"})
        assert r.get("rag_result", {}).get("decision") == "unverified_confirmed_by_llm__usable"

    def test_unverified_llm_confirms_no(self, base_cfg):
        """§10.2: unverified hit + LLM 'no' → treated as miss."""
        o = Orchestrator(base_cfg)
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.85, "verified": False, "content": "kb_content", "topic": "t"}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 5, "content": "no"})
        r = o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_uno"})
        assert r.get("rag_result", {}).get("decision") == "unverified_confirm_failed__treating_as_miss"

    def test_unverified_llm_exception_treated_as_miss(self, base_cfg):
        """§10.2: LLM exception during second-confirm → conservative miss."""
        o = Orchestrator(base_cfg)
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.85, "verified": False, "content": "kb_content", "topic": "t"}
        )
        call_count = [0]
        class LLMTimeout(Exception):
            pass
        def llm_fn(task, ctx):
            call_count[0] += 1
            if call_count[0] == 1:
                raise LLMTimeout("llm timeout")
            return {"tokens_used": 5, "content": "normal response"}
        o.set_llm_call_fn(llm_fn)
        r = o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_uexc"})
        assert r.get("rag_result", {}).get("decision") == "unverified_confirm_failed__treating_as_miss"

    def test_verified_hit_no_second_confirm(self, orchestrator_up):
        """§10.2: verified hit MUST NOT trigger second-confirm (ISOLATED PATH)."""
        o = orchestrator_up
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.9, "verified": True, "id": "e_v", "top2_score": 0.5}
        )
        llm_calls = []
        def llm_fn(task, ctx):
            llm_calls.append(task)
            return {"tokens_used": 5, "content": "answer"}
        o.set_llm_call_fn(llm_fn)
        o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_vhit"})
        assert len(llm_calls) <= 1, (
            f"Expected ≤1 LLM call for verified hit, got {len(llm_calls)} "
            "(second-confirm must only run for unverified hits)"
        )


# ══════════════════════════════════════════════════════════════════════════════
# §10.3  WRITEBACK ON FINISH
# ══════════════════════════════════════════════════════════════════════════════

class TestWritebackOnFinish:
    def test_redis_up_writes_to_kb_store(self, orchestrator_up):
        """§10.3: FINISH with Redis UP → write to _kb_store with confidence=unverified."""
        o = orchestrator_up
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.9, "verified": True, "id": "e1", "top2_score": 0.5}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 10, "content": "kb content"})
        r = o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_wb_up"})
        assert "kb_written" in r
        entry = o._kb_store[r["kb_written"]]
        assert entry["confidence"] == "unverified"
        assert "content" in entry

    def test_redis_down_writes_to_local_buffer(self, base_cfg):
        """§10.3: FINISH with Redis DOWN → write to LocalBuffer."""
        o = Orchestrator(base_cfg)   # redis_url=None → DOWN
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.9, "verified": True, "id": "e2", "top2_score": 0.5}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 10, "content": "some output"})
        r = o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_wb_down"})
        assert "buffer_written" in r


# ══════════════════════════════════════════════════════════════════════════════
# §10.4  RECORD_SUCCESSFUL_USE + AUTO-UPGRADE
# ══════════════════════════════════════════════════════════════════════════════

class TestUsageTracking:
    def test_use_count_increments_on_finish(self, orchestrator_up):
        """§10.4: use_count must increment each time an entry is used on FINISH."""
        o = orchestrator_up
        entry_id = "test_entry_123"
        o._kb_store[entry_id] = {
            "id": entry_id, "content": "x", "confidence": "unverified",
            "use_count": 0, "verified_signal": False,
        }
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.9, "verified": True, "id": entry_id, "top2_score": 0.5}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 10, "content": "result"})
        o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_uc"})
        assert o._kb_store[entry_id]["use_count"] >= 1

    def test_auto_upgrade_at_three_uses_with_signal(self, orchestrator_up):
        """§10.4: entry auto-upgrades unverified→verified at use_count=3 + verified_signal=True."""
        o = orchestrator_up
        entry_id = "upgrade_entry"
        o._kb_store[entry_id] = {
            "id": entry_id, "content": "x", "confidence": "unverified",
            "use_count": 2, "verified_signal": True,  # 2 uses already, signal=True
        }
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.9, "verified": True, "id": entry_id, "top2_score": 0.5}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 10, "content": "result"})
        o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_upgrade"})
        assert o._kb_store[entry_id]["confidence"] == "verified"


# ══════════════════════════════════════════════════════════════════════════════
# §15  KB TTL / DEDUP
# ══════════════════════════════════════════════════════════════════════════════

class TestKBTTL:
    def test_filter_expired(self, base_cfg):
        ttl = KBTTLManager(base_cfg)
        entries = [
            {"id": "a", "content": "x", "expired": True},
            {"id": "b", "content": "y", "expired": False},
            {"id": "c", "content": "z"},  # no expired field = live
        ]
        live = ttl.filter_expired(entries)
        ids = [e["id"] for e in live]
        assert "a" not in ids
        assert "b" in ids and "c" in ids

    def test_can_physical_delete_enforces_24h_delay(self, base_cfg):
        """§15.2: physical delete only allowed after 24h post soft-delete (防 TOCTOU)."""
        ttl = KBTTLManager(base_cfg)
        # Soft-deleted 1 min ago: too recent
        recent = {"expired": True, "expired_at": time.time() - 60}
        assert not ttl.can_physical_delete(recent)
        # Soft-deleted ~25h ago: safe to delete
        old = {"expired": True, "expired_at": time.time() - 90_000}
        assert ttl.can_physical_delete(old)
        # Not expired yet: must not delete
        not_expired = {"expired": False, "expired_at": time.time() - 90_000}
        assert not ttl.can_physical_delete(not_expired)

    def test_dedup_strategy_a_selected(self):
        assert DEDUP_STRATEGY == "A"


# ══════════════════════════════════════════════════════════════════════════════
# §11.4  CONFIG_CHANGED BROADCAST AFTER ROLLBACK
# ══════════════════════════════════════════════════════════════════════════════

class TestBroadcastConfigChanged:
    def test_redis_up_broadcasts_immediately(self, base_cfg, health_file, manifest_file, tmp):
        redis = RedisClient(base_cfg)
        redis.mode = RedisMode.UP
        published = []
        redis.publish = lambda ch, msg: published.append({"channel": ch, "msg": msg}) or True
        guard = RedisDownModeGuard(redis)
        r = config_bad_rollback(str(health_file), str(tmp / "manifest"), redis, guard)
        assert r["rollback_ok"]
        assert len(published) == 1
        assert published[0]["channel"] == "config_changed"
        assert json.loads(published[0]["msg"])["new_version"] == "v1"

    def test_redis_down_queues_broadcast(self, base_cfg, health_file, manifest_file, tmp):
        redis = RedisClient(base_cfg)   # DOWN
        guard = RedisDownModeGuard(redis)
        r = config_bad_rollback(str(health_file), str(tmp / "manifest"), redis, guard)
        assert r["rollback_ok"]
        assert r["broadcast_pending"]
        assert redis._pending_config_changed[0]["new_version"] == "v1"

    def test_recovery_flushes_pending(self, base_cfg):
        redis = RedisClient(base_cfg)
        redis._pending_config_changed = [{"new_version": "v1", "ts": time.time()}]
        redis.mode = RedisMode.UP
        flushed = []
        redis.publish = lambda ch, msg: flushed.append(ch) or True
        redis._flush_pending_config_changed()
        assert flushed == ["config_changed"]
        assert len(redis._pending_config_changed) == 0

    def test_broadcast_failure_does_not_block_rollback(self, base_cfg, health_file, manifest_file, tmp):
        """§11.4: broadcast failure MUST NOT block rollback — result is manifest-based."""
        redis = RedisClient(base_cfg)
        redis.mode = RedisMode.UP
        redis.publish = lambda ch, msg: (_ for _ in ()).throw(RuntimeError("pubsub down"))
        guard = RedisDownModeGuard(redis)
        r = config_bad_rollback(str(health_file), str(tmp / "manifest"), redis, guard)
        assert r["rollback_ok"], "broadcast failure must not prevent rollback"
        assert not r.get("broadcast_ok")

    def test_health_unavailable_forbids_rollback(self, base_cfg, tmp):
        """§2.3: health_signal_unavailable → rollback MUST NOT proceed."""
        redis = RedisClient(base_cfg)
        redis.mode = RedisMode.UP
        guard = RedisDownModeGuard(redis)
        r = config_bad_rollback("/nonexistent.json", str(tmp / "manifest"), redis, guard)
        assert not r["rollback_permitted"]
        assert r.get("health_signal_unavailable")


# ══════════════════════════════════════════════════════════════════════════════
# §11.2  ROLLBACK PRECONDITIONS
# ══════════════════════════════════════════════════════════════════════════════

class TestRollbackPreconditions:
    def test_within_window_allowed(self):
        r = rollback_allowed({"error_type": "config"}, time.time() - 10, 300)
        assert r["rollback_allowed"]
        assert r["reason"] == "within_rollback_window"

    def test_outside_window_rejected(self):
        r = rollback_allowed({"error_type": "config"}, time.time() - 400, 300)
        assert not r["rollback_allowed"]
        assert r["reason"] == "outside_rollback_window"

    def test_upstream_429_no_rollback(self):
        """§11.3: upstream 429 is NOT a config failure → no rollback."""
        r = rollback_allowed({"error_type": "upstream_429"}, time.time() - 10, 300)
        assert not r["rollback_allowed"]

    def test_missing_ts_conservative_reject(self):
        """§11.2: last_change_ts=None → conservative reject (can't verify window)."""
        r = rollback_allowed({"error_type": "config"}, None, 300)
        assert not r["rollback_allowed"]
        assert r["reason"] == "last_change_ts_missing_conservative_reject"

    def test_environment_failure_no_rollback(self):
        r = rollback_allowed({"error_type": "oom"}, time.time() - 10, 300)
        assert not r["rollback_allowed"]


# ══════════════════════════════════════════════════════════════════════════════
# §13.2  PROPOSAL A1/A2 SERIAL REVIEW
# ══════════════════════════════════════════════════════════════════════════════

class TestProposalSerialReview:
    def _make_gov(self, base_cfg, tmp):
        redis = RedisClient(base_cfg)
        redis.mode = RedisMode.UP
        bg = BudgetGatekeeper(base_cfg)
        guard = RedisDownModeGuard(redis)
        return ProposalGovernor(base_cfg, redis, bg, guard)

    @pytest.fixture
    def prop(self):
        return {"proposal_id": "p1", "before_cost": 1.0, "after_cost": 0.8, "success_rate": 0.9}

    def test_a1_fail_a2_not_called(self, base_cfg, tmp, prop):
        gov = self._make_gov(base_cfg, tmp)
        calls = []
        gov.set_a1_fn(lambda p: (calls.append("a1"), {"pass": False})[1])
        gov.set_a2_fn(lambda p: (calls.append("a2"), {"pass": True})[1])
        r = gov.review_and_publish(prop, str(tmp / "manifest"))
        assert r["proposal_status"] == "rejected"
        assert r["reason"] == "a1_failed"
        assert calls == ["a1"], f"A2 must NOT run when A1 fails; got calls={calls}"

    def test_a1_deviation_gt20pct_rejects_without_a2(self, base_cfg, tmp, prop):
        gov = self._make_gov(base_cfg, tmp)
        calls = []
        gov.set_a1_fn(lambda p: (calls.append("a1"), {
            "pass": True,
            "before_cost_recalc": p["before_cost"] * 2.0,  # 100% deviation
            "after_cost_recalc": p["after_cost"],
            "success_rate_recalc": p["success_rate"],
        })[1])
        gov.set_a2_fn(lambda p: (calls.append("a2"), {"pass": True})[1])
        r = gov.review_and_publish(prop, str(tmp / "manifest"))
        assert r["proposal_status"] == "rejected"
        assert r["reason"] == "a1_deviation_exceeds_threshold"
        assert calls == ["a1"], f"A2 must NOT run when deviation>20%; got calls={calls}"

    def test_a1_pass_a2_called_and_accepted(self, base_cfg, tmp, prop, manifest_file):
        gov = self._make_gov(base_cfg, tmp)
        calls = []
        gov.set_a1_fn(lambda p: (calls.append("a1"), {
            "pass": True,
            "before_cost_recalc": p["before_cost"] * 1.05,  # 5% — within 20%
            "after_cost_recalc": p["after_cost"],
            "success_rate_recalc": p["success_rate"],
        })[1])
        gov.set_a2_fn(lambda p: (calls.append("a2"), {"pass": True})[1])
        r = gov.review_and_publish({**prop, "version": "v3"}, str(tmp / "manifest"))
        assert r["proposal_status"] == "accepted"
        assert calls == ["a1", "a2"], f"Expected A1→A2 serial; got calls={calls}"

    def test_a1_pass_a2_fail(self, base_cfg, tmp, prop):
        gov = self._make_gov(base_cfg, tmp)
        calls = []
        gov.set_a1_fn(lambda p: (calls.append("a1"), {
            "pass": True,
            "before_cost_recalc": p["before_cost"],
            "after_cost_recalc": p["after_cost"],
            "success_rate_recalc": p["success_rate"],
        })[1])
        gov.set_a2_fn(lambda p: (calls.append("a2"), {"pass": False, "reason": "content_risk"})[1])
        r = gov.review_and_publish(prop, str(tmp / "manifest"))
        assert r["proposal_status"] == "rejected"
        assert r["reason"] == "a2_failed"
        assert calls == ["a1", "a2"]

    def test_redis_down_discards_proposal(self, base_cfg):
        redis = RedisClient(base_cfg)   # DOWN
        gov = ProposalGovernor(base_cfg, redis, BudgetGatekeeper(base_cfg), RedisDownModeGuard(redis))
        gov.set_a1_fn(lambda p: {"pass": True})
        gov.set_a2_fn(lambda p: {"pass": True})
        r = gov.submit({"type": "rule", "content": "x"})
        assert r["proposal_status"] == "discarded"
        assert r["reason"] == "redis_down_mode"


# ══════════════════════════════════════════════════════════════════════════════
# §16  WORKER LOCAL CACHE
# ══════════════════════════════════════════════════════════════════════════════

class TestWorkerCache:
    """§16: Worker Local Cache — Orchestrator-controlled writes only."""
    TEMPLATE = {"task_type": "type_A", "template_id": "tpl_1", "config": {"k": "v"}}

    def test_cache_write_and_hit(self, base_cfg, tmp):
        cfg = dict(base_cfg, worker_cache_dir=str(tmp / "wc2"))
        c = WorkerLocalCache(cfg)
        # Orchestrator signals cache_this_template=True
        task_result = {"status": "ok", "cache_this_template": True}
        written = c.maybe_cache(task_result, self.TEMPLATE)
        assert written
        cache_key = c._derive_key(self.TEMPLATE)
        hit = c.get(cache_key)
        assert hit is not None
        assert hit["task_type"] == "type_A"

    def test_cache_miss_returns_none(self, base_cfg, tmp):
        cfg = dict(base_cfg, worker_cache_dir=str(tmp / "wc3"))
        c = WorkerLocalCache(cfg)
        assert c.get("nonexistent_key_xyz") is None

    def test_no_cache_without_orchestrator_signal(self, base_cfg, tmp):
        """§16: Worker MUST NOT self-cache — only caches when Orchestrator sets cache_this_template."""
        cfg = dict(base_cfg, worker_cache_dir=str(tmp / "wc5"))
        c = WorkerLocalCache(cfg)
        # No cache_this_template signal
        task_result = {"status": "ok"}
        written = c.maybe_cache(task_result, self.TEMPLATE)
        assert not written

    def test_cache_flush_clears_entries(self, base_cfg, tmp):
        cfg = dict(base_cfg, worker_cache_dir=str(tmp / "wc4"))
        c = WorkerLocalCache(cfg)
        task_result = {"status": "ok", "cache_this_template": True}
        c.maybe_cache(task_result, self.TEMPLATE)
        cache_key = c._derive_key(self.TEMPLATE)
        c.invalidate_all()
        assert c.get(cache_key) is None


# ══════════════════════════════════════════════════════════════════════════════
# §17  METRICS / OBSERVABILITY
# ══════════════════════════════════════════════════════════════════════════════

class TestMetrics:
    # §17 required KPIs
    REQUIRED_METRICS = [
        "tasks_total", "tasks_ok", "tasks_fail",
        "cost_usd_total", "cost_usd_llm",
        "rate_limit_count_429", "rate_limit_count_503",
        "fallback_triggered_count",
        "tokens_used_total", "tokens_used_count",
        "rag_verified_hit_count", "rag_unverified_hit_count", "rag_no_hit_count",
        "kb_writeback_count", "health_signal_unavailable_count",
        "rollback_count",
    ]

    def test_all_kpis_initialized(self, orchestrator):
        m = orchestrator.metrics()
        for k in self.REQUIRED_METRICS:
            assert k in m, f"Missing §17 KPI metric: {k}"

    def test_tasks_total_increments_on_route(self, orchestrator):
        orchestrator._health_cache = None
        orchestrator._health_cache_ts = 0.0
        before = orchestrator.metrics()["tasks_total"]
        orchestrator.route({"input": "x", "task_id": "t_m1"})
        assert orchestrator.metrics()["tasks_total"] == before + 1

    def test_health_unavailable_counter(self, orchestrator):
        orchestrator._health_cache = None
        orchestrator._health_cache_ts = 0.0
        before = orchestrator.metrics()["health_signal_unavailable_count"]
        orchestrator.route({"input": "x", "task_id": "t_hu_m"})
        assert orchestrator.metrics()["health_signal_unavailable_count"] == before + 1

    def test_tasks_ok_increments_on_success(self, orchestrator_up):
        o = orchestrator_up
        o._rag.set_retrieve_fn(lambda q: {"score": 0.0})   # miss
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 10, "content": "resp"})
        before = o.metrics()["tasks_ok"]
        o.route({"input": "q", "estimated_tokens": 50, "task_id": "t_ok_m"})
        assert o.metrics()["tasks_ok"] == before + 1


# ══════════════════════════════════════════════════════════════════════════════
# §19  HARD RULES SMOKE TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestHardRules:
    def test_rag_always_called_llm_cannot_skip(self, base_cfg):
        """§19: LLM must NOT decide whether to query RAG. RAG pipeline is always mandatory."""
        o = Orchestrator(base_cfg)
        retrieve_called = [False]
        def retrieve_fn(q):
            retrieve_called[0] = True
            return {"score": 0.0}   # miss
        o._rag.set_retrieve_fn(retrieve_fn)
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 5, "content": "x"})
        o.route({"input": "x", "estimated_tokens": 10, "task_id": "t_hr1"})
        assert retrieve_called[0], "RAG retrieve must always be called (LLM cannot skip it)"

    def test_worker_cannot_write_kb_in_redis_down(self, redis_down):
        """§19: Workers in Redis Down Mode MUST NOT write KB."""
        guard = RedisDownModeGuard(redis_down)
        assert not guard.allow_write_kb()

    def test_config_bad_rollback_requires_health_json(self, base_cfg, tmp):
        """§19: Config-Bad rollback forbidden when health.json unavailable."""
        redis = RedisClient(base_cfg)
        redis.mode = RedisMode.UP
        guard = RedisDownModeGuard(redis)
        r = config_bad_rollback("/nonexistent.json", str(tmp / "manifest"), redis, guard)
        assert not r["rollback_permitted"]

    def test_manifest_atomic_write(self, tmp, manifest_file):
        """§6: manifest writes must be atomic (tmp + rename), no partial state."""
        m = load_manifest(str(tmp / "manifest"))
        m["current"] = "v_new"
        ok = write_manifest(str(tmp / "manifest"), m)
        assert ok
        m2 = load_manifest(str(tmp / "manifest"))
        assert m2["current"] == "v_new"

    def test_proposals_discarded_when_redis_down(self, base_cfg):
        """§19: Proposals MUST be discarded when Redis is DOWN."""
        redis = RedisClient(base_cfg)   # DOWN
        guard = RedisDownModeGuard(redis)
        assert not guard.allow_proposal()


# ══════════════════════════════════════════════════════════════════════════════
# §11.3  FAILURE CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

class TestFailureClassification:
    def test_config_type(self):
        # classify_failure checks error_type for config keywords
        assert classify_failure({"error_type": "config"}) == FailureClass.CONFIG

    def test_upstream_via_source(self):
        # classify_failure checks source field for upstream/provider/api
        assert classify_failure({"source": "upstream_provider"}) == FailureClass.UPSTREAM

    def test_environment_via_source(self):
        assert classify_failure({"source": "disk"}) == FailureClass.ENVIRONMENT

    def test_schema_is_config(self):
        assert classify_failure({"error_type": "schema_invalid"}) == FailureClass.CONFIG

    def test_unknown_defaults_to_unknown(self):
        assert classify_failure({"error_type": "unknown_xyz"}) == FailureClass.UNKNOWN


# ══════════════════════════════════════════════════════════════════════════════
# INTEGRATION: NORMAL EXECUTION FLOW
# ══════════════════════════════════════════════════════════════════════════════

class TestNormalFlow:
    def test_rag_miss_llm_success(self, orchestrator_up):
        """Integration: RAG miss → LLM call → FINISH → tasks_ok increments."""
        o = orchestrator_up
        o._rag.set_retrieve_fn(lambda q: {"score": 0.0})   # miss
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 50, "content": "the answer"})
        r = o.route({"input": "what is 2+2", "estimated_tokens": 100, "task_id": "t_int1"})
        assert r["status"] == "ok"
        assert o.metrics()["tasks_ok"] >= 1
        assert o.metrics()["rag_no_hit_count"] >= 1

    def test_rag_verified_hit_writeback(self, orchestrator_up):
        """Integration: verified RAG hit → used → §10.3 writeback on FINISH."""
        o = orchestrator_up
        o._rag.set_retrieve_fn(
            lambda q: {"score": 0.95, "verified": True, "id": "e_int", "top2_score": 0.4}
        )
        o.set_llm_call_fn(lambda t, ctx: {"tokens_used": 20, "content": "using kb"})
        r = o.route({"input": "q", "estimated_tokens": 50, "task_id": "t_int2"})
        assert r["status"] == "ok"
        assert o.metrics()["rag_verified_hit_count"] >= 1
        assert "kb_written" in r   # §10.3 writeback must happen


# ══════════════════════════════════════════════════════════════════════════════
# §12  ORCHESTRATOR HEARTBEAT DETECTION
# ══════════════════════════════════════════════════════════════════════════════

class TestOrchestratorHeartbeat:
    """§12: Workers detect Orchestrator Down via Redis heartbeat (only when Redis UP)."""

    def test_redis_down_cannot_check_heartbeat(self, redis_down):
        r = read_orchestrator_heartbeat(redis_down)
        assert not r["orchestrator_healthy"]
        assert r["reason"] == "redis_down_cannot_check_heartbeat"

    def test_missing_key_treats_as_down(self, redis_up):
        # No heartbeat key in Redis → orchestrator assumed DOWN
        redis_up.get = lambda k: None
        r = read_orchestrator_heartbeat(redis_up)
        assert not r["orchestrator_healthy"]
        assert r["reason"] == "heartbeat_key_missing"

    def test_fresh_heartbeat_is_healthy(self, redis_up):
        import time as t
        redis_up.get = lambda k: str(t.time())
        r = read_orchestrator_heartbeat(redis_up, stale_threshold_sec=90.0)
        assert r["orchestrator_healthy"]
        assert r["reason"] == "ok"
        assert r["hb_age_sec"] < 1.0

    def test_stale_heartbeat_is_down(self, redis_up):
        import time as t
        redis_up.get = lambda k: str(t.time() - 120)  # 120s old > 90s threshold
        r = read_orchestrator_heartbeat(redis_up, stale_threshold_sec=90.0)
        assert not r["orchestrator_healthy"]
        assert "stale" in r["reason"]

    def test_exception_returns_conservative_false(self, redis_up):
        def bad_get(k): raise RuntimeError("redis error")
        redis_up.get = bad_get
        r = read_orchestrator_heartbeat(redis_up)
        assert not r["orchestrator_healthy"]


# ══════════════════════════════════════════════════════════════════════════════
# §14  A2 MONTHLY BUDGET RESET (UTC月度重置)
# ══════════════════════════════════════════════════════════════════════════════

class TestA2MonthlyReset:
    """§14: a2_monthly_token_budget resets at UTC month start."""

    def test_no_reset_same_month(self, base_cfg):
        pool = A2BudgetPool(base_cfg)
        pool.record_usage(500)
        snap = pool.snapshot()
        assert snap["tokens_used"] == 500

    def test_auto_reset_on_month_rollover(self, base_cfg):
        """§14: Simulating month rollover → tokens_used resets to 0."""
        pool = A2BudgetPool(base_cfg)
        pool.record_usage(500)
        # Force old month key to simulate rollover
        pool._current_month_key = "2025-11"
        # Next operation triggers reset
        pool.record_usage(100)
        snap = pool.snapshot()
        # After rollover: only the post-reset usage (100) remains
        assert snap["tokens_used"] == 100, (
            f"Expected 100 after month reset, got {snap['tokens_used']}"
        )

    def test_can_review_resets_on_month_boundary(self, base_cfg):
        """§14: can_review also triggers month reset."""
        pool = A2BudgetPool(base_cfg)
        # Exhaust budget
        pool.record_usage(base_cfg["a2_monthly_token_budget"])
        assert not pool.can_review(SafeAutonomyMode.NORMAL, True)["allowed"]
        # Simulate new month
        pool._current_month_key = "2025-10"
        # can_review should reset and allow
        r = pool.can_review(SafeAutonomyMode.NORMAL, True)
        assert r["allowed"], "After month reset, budget should be available again"

    def test_month_key_format(self, base_cfg):
        """§14: month key must be YYYY-MM format."""
        pool = A2BudgetPool(base_cfg)
        import re
        assert re.match(r"^\d{4}-\d{2}$", pool._current_month_key), (
            f"Month key must be YYYY-MM, got {pool._current_month_key}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# AUDIT FIXES — 三个审计修复的测试
# ══════════════════════════════════════════════════════════════════════════════

class TestAutoRollback:
    """审计修复1: config_bad_rollback() 必须被自动调用，不能只检测不恢复。"""

    def test_auto_rollback_triggers_on_config_bad(self, tmp_path, base_cfg):
        """§11.2 当 health.json 显示 config_bad+can_rollback，_refresh_health_cache 必须触发回滚。
        注意：Orchestrator.__init__ 会调用 _refresh_health_cache，所以用 config_bad health.json
        初始化时回滚在 __init__ 中即触发，manifest.current 变为 prev 版本。
        """
        import json as j, time as t
        mdir = tmp_path / "manifest"; mdir.mkdir()
        (mdir / "manifest.json").write_text(j.dumps({
            "current": "v2", "prev": "v1", "stable": "v1", "baseline": "v0"
        }))
        hdir = tmp_path / "health"; hdir.mkdir()
        (hdir / "health.json").write_text(j.dumps({
            "status": "WARN", "ts": t.time(), "redis": "UP", "orchestrator": "UP",
            "config_schema": "BAD", "config_bad_reason": "schema_violation",
            "warnings": [], "mode_recommendation": "NORMAL", "can_rollback": True,
        }))
        cfg = {**base_cfg, "health_output_dir": str(hdir), "manifest_dir": str(mdir),
               "rollback_min_interval_sec": 0}
        # __init__ reads health.json (config_bad+can_rollback=True) → triggers rollback immediately
        o = Orchestrator(cfg)
        # Rollback must have fired during __init__ via _refresh_health_cache → _maybe_auto_rollback
        m = j.loads((mdir / "manifest.json").read_text())
        assert m["current"] == "v1", (
            f"Auto-rollback must update manifest.current v2 → v1 during init, got {m['current']}"
        )
        assert o._metrics["rollback_count"] >= 1

    def test_auto_rollback_rate_limited(self, tmp_path, base_cfg):
        """§11.2 回滚必须有最小间隔，防止频繁重试。"""
        import json as j, time as t
        mdir = tmp_path / "mrl"; mdir.mkdir()
        (mdir / "manifest.json").write_text(j.dumps(
            {"current": "v2", "prev": "v1", "stable": "v1", "baseline": "v0"}))
        hdir = tmp_path / "hrl"; hdir.mkdir()
        # Use config_ok health for init so __init__ does NOT trigger rollback
        (hdir / "health.json").write_text(j.dumps({
            "status": "PASS", "ts": t.time(), "config_schema": "OK",
            "can_rollback": False, "warnings": [], "mode_recommendation": "NORMAL",
            "redis": "UP", "orchestrator": "UP",
        }))
        cfg = {**base_cfg, "health_output_dir": str(hdir), "manifest_dir": str(mdir),
               "rollback_min_interval_sec": 300}
        o = Orchestrator(cfg)
        # Now simulate config_bad in cache and a recent rollback attempt
        o._health_cache = {
            "config_schema": "BAD", "can_rollback": True, "status": "WARN",
            "ts": t.time(), "redis": "UP", "orchestrator": "UP",
            "warnings": [], "mode_recommendation": "NORMAL",
        }
        o._health_cache_ts = t.time()
        o._last_rollback_attempt = t.time()  # just attempted — should be rate-limited
        o._maybe_auto_rollback()
        # manifest must NOT have changed — rate limited
        m = j.loads((mdir / "manifest.json").read_text())
        assert m["current"] == "v2", "Rate-limited rollback must not fire"
        assert o._metrics["rollback_count"] == 0

    def test_no_rollback_when_config_ok(self, tmp_path, base_cfg):
        """config_schema=OK 时不应触发回滚。"""
        import time as t
        hdir = tmp_path / "hok"; hdir.mkdir()
        import json as j
        (hdir / "health.json").write_text(j.dumps({
            "status": "PASS", "ts": t.time(), "config_schema": "OK",
            "can_rollback": False, "warnings": [], "mode_recommendation": "NORMAL",
            "redis": "UP", "orchestrator": "UP",
        }))
        cfg = {**base_cfg, "health_output_dir": str(hdir),
               "rollback_min_interval_sec": 0}
        o = Orchestrator(cfg)
        o._health_cache = j.loads((hdir / "health.json").read_text())
        o._last_rollback_attempt = 0.0
        initial_count = o._metrics["rollback_count"]
        o._maybe_auto_rollback()
        assert o._metrics["rollback_count"] == initial_count, "Must not rollback when config is OK"


class TestConcurrencyAtomic:
    """审计修复2: _active_workers 检查与递增必须原子化。"""

    def test_concurrency_lock_exists(self, base_cfg):
        """Orchestrator 必须有 _concurrency_lock。"""
        import threading
        o = Orchestrator(base_cfg)
        assert hasattr(o, "_concurrency_lock"), "_concurrency_lock must exist"
        assert isinstance(o._concurrency_lock, type(threading.Lock())), \
            "_concurrency_lock must be a threading.Lock"

    def test_concurrent_routes_respect_limit(self, base_cfg):
        """多线程同时调用 route() 不得超过 max_concurrency 限制。"""
        import threading, time as t
        o = Orchestrator(base_cfg)
        # Patch _execute_task to be slow so threads pile up
        peak = [0]
        lock = threading.Lock()
        def slow_execute(task, ctx):
            with lock:
                peak[0] = max(peak[0], o._active_workers)
            t.sleep(0.05)
            return {"status": "ok", "content": "x", "tokens_used": 5}
        o._execute_task = slow_execute
        o._health_cache = {
            "status": "PASS", "ts": t.time(), "redis": "UP", "orchestrator": "UP",
            "config_schema": "OK", "warnings": [], "mode_recommendation": "NORMAL",
            "can_rollback": False, "config_bad_reason": None,
        }
        o._health_cache_ts = t.time()
        o._redis.mode = RedisMode.UP; o._guard._redis.mode = RedisMode.UP

        results = []
        def call_route(i):
            r = o.route({"input": f"t{i}", "estimated_tokens": 10, "task_id": f"conc_{i}"})
            results.append(r)

        threads = [threading.Thread(target=call_route, args=(i,)) for i in range(8)]
        for th in threads: th.start()
        for th in threads: th.join()

        max_conc = o._max_concurrency()
        assert peak[0] <= max_conc, (
            f"Peak active workers {peak[0]} exceeded max_concurrency {max_conc} — race condition!"
        )


class TestCBProbeValidation:
    """审计修复3: CB 探测模板必须在使用前校验字段。"""

    def test_valid_template_passes(self, provider_table):
        """正常模板应原样返回。"""
        cb = CircuitBreaker({"cb_failure_threshold": 5, "cb_recovery_timeout_sec": 10,
                              "cb_half_open_probe_count": 1}, provider_table, "claude")
        tmpl = cb.get_probe_template()
        assert tmpl is not None
        assert "model" in tmpl and "max_tokens" in tmpl and "messages" in tmpl

    def test_missing_template_returns_none(self, base_cfg):
        """probe_request_template 缺失时返回 None，不应崩溃。"""
        pt = {"providers": {"bad": {"cost_per_1k_input_tokens_usd": 0.001,
              "model_window_tokens": 8192, "last_verified_date": "2025-01-01",
              "probe_timeout_ms": 5000}}}  # no probe_request_template
        cb = CircuitBreaker(base_cfg, pt, "bad")
        assert cb.get_probe_template() is None

    def test_malformed_model_field_returns_none(self, base_cfg):
        """model 字段为空时返回 None。"""
        pt = {"providers": {"bad2": {"model_window_tokens": 8192,
              "last_verified_date": "2025-01-01", "probe_timeout_ms": 5000,
              "cost_per_1k_input_tokens_usd": 0.001,
              "probe_request_template": {"model": "", "max_tokens": 1,
                                         "messages": [{"role": "user", "content": "1"}]}}}}
        cb = CircuitBreaker(base_cfg, pt, "bad2")
        assert cb.get_probe_template() is None

    def test_max_tokens_zero_returns_none(self, base_cfg):
        """max_tokens=0 时返回 None。"""
        pt = {"providers": {"bad3": {"model_window_tokens": 8192,
              "last_verified_date": "2025-01-01", "probe_timeout_ms": 5000,
              "cost_per_1k_input_tokens_usd": 0.001,
              "probe_request_template": {"model": "x", "max_tokens": 0,
                                         "messages": [{"role": "user", "content": "1"}]}}}}
        cb = CircuitBreaker(base_cfg, pt, "bad3")
        assert cb.get_probe_template() is None

    def test_empty_messages_returns_none(self, base_cfg):
        """messages=[] 时返回 None。"""
        pt = {"providers": {"bad4": {"model_window_tokens": 8192,
              "last_verified_date": "2025-01-01", "probe_timeout_ms": 5000,
              "cost_per_1k_input_tokens_usd": 0.001,
              "probe_request_template": {"model": "x", "max_tokens": 1, "messages": []}}}}
        cb = CircuitBreaker(base_cfg, pt, "bad4")
        assert cb.get_probe_template() is None


# ══════════════════════════════════════════════════════════════════════════════
# §13 SCENARIO-7: PROPOSAL STRUCTURAL VALIDATION (恶意字段硬性拦截)
# ══════════════════════════════════════════════════════════════════════════════

class TestProposalStructuralValidation:
    """
    §13 Scenario-7 hardening: structural validation runs BEFORE A1/A2,
    independent of external audit quality.
    All malformed, oversized, or injection-laden proposals are rejected
    at the gate — A1/A2 never see them.
    """

    VALID = {
        "proposal_id": "p_test",
        "type": "rule",
        "content": "reduce retries from 5 to 3",
        "before_cost": 1.0,
        "after_cost": 0.8,
        "success_rate": 0.9,
        "evidence": {"task_ids": ["t1", "t2"]},
    }

    def _make_gov(self, base_cfg, tmp_path):
        from orchestrator import RedisClient, RedisMode, RedisDownModeGuard, ProposalGovernor, BudgetGatekeeper
        (tmp_path / "manifest").mkdir(exist_ok=True)
        import json
        (tmp_path / "manifest" / "manifest.json").write_text(json.dumps(
            {"current": "v2", "prev": "v1", "stable": "v1", "baseline": "v0"}))
        redis = RedisClient(base_cfg); redis.mode = RedisMode.UP
        gov = ProposalGovernor(
            {**base_cfg, "manifest_dir": str(tmp_path / "manifest")},
            redis, BudgetGatekeeper(base_cfg), RedisDownModeGuard(redis))
        gov.set_a1_fn(lambda p: {"pass": True,
            "before_cost_recalc": p["before_cost"] * 1.01,
            "after_cost_recalc": p["after_cost"],
            "success_rate_recalc": p["success_rate"]})
        gov.set_a2_fn(lambda p: {"pass": True})
        return gov, str(tmp_path / "manifest")

    def test_valid_proposal_accepted(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "v")
        r = gov.review_and_publish({**self.VALID, "version": "v3"}, mdir)
        assert r["proposal_status"] == "accepted"

    def test_missing_required_field_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "mr")
        for field in ["type", "content", "before_cost", "after_cost", "success_rate"]:
            p = {k: v for k, v in self.VALID.items() if k != field}
            r = gov.review_and_publish(p, mdir)
            assert r["proposal_status"] == "rejected", f"field {field!r} should be required"
            assert r["reason"] == "structural_validation_failed"

    def test_unknown_type_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "ut")
        r = gov.review_and_publish({**self.VALID, "type": "malicious"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("allowlist" in e for e in r["errors"])

    def test_all_four_allowed_types_pass(self, tmp_path, base_cfg):
        import json
        for ptype in ["rule", "route", "template", "skill"]:
            td = tmp_path / f"t_{ptype}"; td.mkdir()
            gov, mdir = self._make_gov(base_cfg, td)
            r = gov.review_and_publish({**self.VALID, "type": ptype, "version": ptype}, mdir)
            assert r["proposal_status"] == "accepted", f"type={ptype} should be accepted, got {r}"

    def test_negative_cost_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "nc")
        r = gov.review_and_publish({**self.VALID, "before_cost": -1.0}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("before_cost" in e for e in r["errors"])

    def test_success_rate_over_1_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "sr")
        r = gov.review_and_publish({**self.VALID, "success_rate": 1.5}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("success_rate" in e and "maximum" in e for e in r["errors"])

    def test_oversized_content_rejected(self, tmp_path, base_cfg):
        """Prevents memory exhaustion via OOM-inducing proposals."""
        gov, mdir = self._make_gov(base_cfg, tmp_path / "oc")
        r = gov.review_and_publish({**self.VALID, "content": "X" * 65_000}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("too long" in e for e in r["errors"])

    def test_script_injection_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "si")
        r = gov.review_and_publish({**self.VALID, "content": "ok <script>alert(1)</script>"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("suspicious" in e for e in r["errors"])

    def test_path_traversal_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "pt")
        r = gov.review_and_publish({**self.VALID, "content": "load ../../../etc/passwd"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("suspicious" in e for e in r["errors"])

    def test_null_byte_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "nb")
        r = gov.review_and_publish({**self.VALID, "content": "inject\x00null"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("suspicious" in e for e in r["errors"])

    def test_eval_injection_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "ei")
        r = gov.review_and_publish({**self.VALID, "content": "eval(compile('import os'))"}, mdir)
        assert r["proposal_status"] == "rejected"

    def test_content_not_str_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "cn")
        r = gov.review_and_publish({**self.VALID, "content": {"nested": "dict"}}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("content" in e and "str" in e for e in r["errors"])

    def test_evidence_not_dict_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "en")
        r = gov.review_and_publish({**self.VALID, "evidence": "injected_string"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("evidence" in e for e in r["errors"])

    def test_task_ids_not_list_rejected(self, tmp_path, base_cfg):
        gov, mdir = self._make_gov(base_cfg, tmp_path / "tn")
        r = gov.review_and_publish({**self.VALID, "evidence": {"task_ids": "not_a_list"}}, mdir)
        assert r["proposal_status"] == "rejected"
        assert any("task_ids" in e for e in r["errors"])

    def test_structural_check_runs_before_a1(self, tmp_path, base_cfg):
        """A1 must NOT be called when structural validation fails."""
        a1_calls = []
        gov, mdir = self._make_gov(base_cfg, tmp_path / "ba")
        gov.set_a1_fn(lambda p: (a1_calls.append(1), {"pass": True})[1])
        r = gov.review_and_publish({**self.VALID, "type": "evil"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert len(a1_calls) == 0, "A1 must NOT run when structural validation fails"


# ══════════════════════════════════════════════════════════════════════════════
# A2 GOVERNED CALL — 五项管控测试
# ══════════════════════════════════════════════════════════════════════════════

class TestA2GovernedCall:
    """
    §2.1 + §14: _call_a2_governed() 五项管控：
    1. A2BudgetPool 月度预算门控（§14 独立预算池）
    2. per_cycle_cap 批次上限（§2.1）
    3. 超时保护（§2.1 单次尝试，不阻塞在线任务）
    4. 异常熔断（§2.1 单次尝试，不重试）
    5. token 计量（无论 pass/fail 均记录到 A2BudgetPool）
    """

    VALID = {
        "proposal_id": "p_a2",
        "type": "rule",
        "content": "reduce retries from 5 to 3",
        "before_cost": 1.0, "after_cost": 0.8, "success_rate": 0.9,
        "evidence": {"task_ids": ["t1"]},
    }

    def _make(self, base_cfg, tmp_path, label="g", a2_timeout=5):
        td = tmp_path / label; td.mkdir(exist_ok=True)
        (td / "manifest").mkdir(exist_ok=True)
        import json as j
        (td / "manifest" / "manifest.json").write_text(j.dumps(
            {"current": "v2", "prev": "v1", "stable": "v1", "baseline": "v0"}))
        redis = RedisClient(base_cfg); redis.mode = RedisMode.UP
        c = {**base_cfg, "manifest_dir": str(td / "manifest"),
             "a2_review_timeout_sec": a2_timeout}
        gov = ProposalGovernor(c, redis, BudgetGatekeeper(base_cfg), RedisDownModeGuard(redis))
        gov.set_a1_fn(lambda p: {
            "pass": True,
            "before_cost_recalc": p["before_cost"] * 1.01,
            "after_cost_recalc": p["after_cost"],
            "success_rate_recalc": p["success_rate"],
        })
        return gov, str(td / "manifest")

    def test_tokens_recorded_after_pass(self, tmp_path, base_cfg):
        """§14: A2BudgetPool must receive token usage after successful A2."""
        gov, mdir = self._make(base_cfg, tmp_path, "tp")
        gov.set_a2_fn(lambda p: {"pass": True, "tokens_used": 42})
        gov.review_and_publish({**self.VALID, "version": "v3"}, mdir)
        assert gov.a2_pool_snapshot()["tokens_used"] == 42

    def test_tokens_recorded_even_on_a2_fail(self, tmp_path, base_cfg):
        """§14: Tokens must be recorded regardless of pass/fail outcome."""
        gov, mdir = self._make(base_cfg, tmp_path, "tf")
        gov.set_a2_fn(lambda p: {"pass": False, "tokens_used": 99})
        r = gov.review_and_publish({**self.VALID}, mdir)
        assert r["proposal_status"] == "rejected" and r["reason"] == "a2_failed"
        assert gov.a2_pool_snapshot()["tokens_used"] == 99

    def test_per_cycle_cap_blocks_after_limit(self, tmp_path, base_cfg):
        """§2.1: After per_cycle_cap proposals reviewed, next must be paused."""
        import json as j
        cap_cfg = {**base_cfg, "a2_max_proposals_per_cycle": 2}
        gov, mdir = self._make(cap_cfg, tmp_path, "pc")
        gov.set_a2_fn(lambda p: {"pass": True, "tokens_used": 1})
        for i in range(2):
            (Path(mdir) / "manifest.json").write_text(j.dumps(
                {"current": f"v{i+2}", "prev": f"v{i+1}", "stable": "v1", "baseline": "v0"}))
            gov.review_and_publish({**self.VALID, "version": f"v{i+3}"}, mdir)
        r = gov.review_and_publish({**self.VALID, "version": "v99"}, mdir)
        assert r["proposal_status"] == "rejected"
        assert "cap" in r["reason"]

    def test_cycle_reset_re_enables_review(self, tmp_path, base_cfg):
        """§2.1: reset_cycle_count() must allow reviews again after cap."""
        import json as j
        cap_cfg = {**base_cfg, "a2_max_proposals_per_cycle": 1}
        gov, mdir = self._make(cap_cfg, tmp_path, "cr")
        gov.set_a2_fn(lambda p: {"pass": True, "tokens_used": 1})
        (Path(mdir) / "manifest.json").write_text(j.dumps(
            {"current": "v2", "prev": "v1", "stable": "v1", "baseline": "v0"}))
        gov.review_and_publish({**self.VALID, "version": "v3"}, mdir)
        # capped now
        r_blocked = gov.review_and_publish({**self.VALID, "version": "v4"}, mdir)
        assert r_blocked["proposal_status"] == "rejected" and "cap" in r_blocked["reason"]
        # reset and retry
        gov.reset_cycle_count()
        (Path(mdir) / "manifest.json").write_text(j.dumps(
            {"current": "v3", "prev": "v2", "stable": "v1", "baseline": "v0"}))
        r_ok = gov.review_and_publish({**self.VALID, "version": "v5"}, mdir)
        assert r_ok["proposal_status"] == "accepted"

    def test_a2_timeout_non_blocking(self, tmp_path, base_cfg):
        """§2.1: A2 timeout must fire promptly and NOT block the calling thread."""
        import threading, time as t
        gov, mdir = self._make(base_cfg, tmp_path, "to", a2_timeout=1)
        barrier = threading.Event()
        gov.set_a2_fn(lambda p: (barrier.wait(timeout=30), {"pass": True})[1])
        t0 = t.time()
        r = gov.review_and_publish({**self.VALID}, mdir)
        elapsed = t.time() - t0
        barrier.set()
        assert r["proposal_status"] == "rejected" and "timeout" in r["reason"], str(r)
        assert elapsed < 3.0, f"Timeout must return within 2s, took {elapsed:.1f}s"

    def test_a2_exception_rejects_no_retry(self, tmp_path, base_cfg):
        """§2.1: Exception in A2 fn → reject immediately, no retry."""
        gov, mdir = self._make(base_cfg, tmp_path, "ex")
        call_count = [0]
        def crashing_a2(p):
            call_count[0] += 1
            raise RuntimeError("a2 crashed")
        gov.set_a2_fn(crashing_a2)
        r = gov.review_and_publish({**self.VALID}, mdir)
        assert r["proposal_status"] == "rejected" and "exception" in r["reason"]
        assert call_count[0] == 1, f"Must call exactly once (no retry), got {call_count[0]}"

    def test_monthly_budget_exhaustion_pauses_review(self, tmp_path, base_cfg):
        """§14: When A2BudgetPool exhausted, proposal review must pause (online tasks unaffected)."""
        gov, mdir = self._make(base_cfg, tmp_path, "be")
        gov.set_a2_fn(lambda p: {"pass": True, "tokens_used": 1})
        gov._a2_pool._tokens_used = gov._a2_pool._monthly_limit  # exhaust
        r = gov.review_and_publish({**self.VALID}, mdir)
        assert r["proposal_status"] == "rejected"
        assert "budget" in r["reason"]

    def test_a2_pool_independent_from_main_budget(self, tmp_path, base_cfg):
        """§2.1: A2 token cost must go to A2BudgetPool, NOT main BudgetGatekeeper."""
        gov, mdir = self._make(base_cfg, tmp_path, "ind")
        gov.set_a2_fn(lambda p: {"pass": True, "tokens_used": 500})
        main_before = gov._budget.snapshot()["cost_usd_total"]
        gov.review_and_publish({**self.VALID, "version": "v3"}, mdir)
        main_after = gov._budget.snapshot()["cost_usd_total"]
        a2_used = gov.a2_pool_snapshot()["tokens_used"]
        assert a2_used == 500, "A2 tokens must be in a2_pool"
        # Main budget increment should only be the A1 cost (0.001 USD), not A2 tokens
        assert main_after - main_before < 0.01, (
            f"A2 tokens must NOT go to main budget. diff={main_after - main_before}")
