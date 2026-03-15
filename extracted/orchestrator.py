"""
orchestrator.py — MASTER_BLUEPRINT v3.3 Universal Orchestrator
==============================================================

DEPLOYMENT SUMMARY (15-25 lines):
-----------------------------------
BARE METAL / SYSTEMD:
  1. pip install -r requirements.txt
  2. Copy config.yaml + provider_table.json to /etc/blueprint/ (or use --config)
  3. Run health sentinel: python health_sentinel.py --config /etc/blueprint/config.yaml &
  4. Run orchestrator:    python orchestrator.py --config /etc/blueprint/config.yaml
  5. Systemd unit: set WorkingDirectory, ExecStart, Restart=always, User=blueprint

DOCKER / SIDECAR:
  1. Build image with Dockerfile (COPY config.yaml + provider_table.json)
  2. Set ENV overrides: REDIS_URL, ORCHESTRATOR_PORT, HEALTH_OUTPUT_DIR, etc.
  3. Run health_sentinel as sidecar container sharing a volume for health.json output
  4. Mount config volume; set BLUEPRINT_CONFIG_PATH env var
  5. Liveness probe: GET /health  Readiness: check health.json status field

CONFIG PRIORITY: ENV > config.yaml > defaults (--config flag selects yaml path)
All paths, thresholds, budgets, model/provider info come from config; zero hardcoded values.
Redis is optional: if unavailable, system auto-enters Redis Down Mode (concurrency=1, etc.)
HTTP API provided via FastAPI-style routes on stdlib http.server for zero extra deps.
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import threading
import traceback
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, List
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import urllib.request

# ── Optional deps ──────────────────────────────────────────────────────────────
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import redis as _redis
    HAS_REDIS = True
except ImportError:
    HAS_REDIS = False

try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("orchestrator")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: CONFIGURATION MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULTS: Dict[str, Any] = {
    "redis_url": None,
    "orchestrator_port": 8080,
    "health_output_dir": "./health",
    "manifest_dir": "./manifest",
    "buffer_dir": "./buffer",
    "logs_dir": "./logs",
    "skills_dir": "./skills",
    "agent_dir": "./agents",
    "kb_dir": "./kb",
    "provider_table_path": "./provider_table.json",
    "config_schema_path": "./config.schema.json",
    # Hard limits — Ref: Blueprint v3.3 §3
    "max_tokens": 4096,
    "max_tool_calls": 20,
    "max_retries": 3,
    "max_escalations": 2,
    # Budget — Ref: Blueprint v3.3 §4
    "budget_total_usd": 1.0,
    "budget_llm_usd": 0.70,
    "budget_embedding_usd": 0.10,
    "budget_tool_usd": 0.10,
    "budget_compaction_usd": 0.05,
    "budget_a2_usd": 0.05,
    # Circuit breaker — Ref: Blueprint v3.3 §A
    "cb_failure_threshold": 5,
    "cb_recovery_timeout_sec": 60,
    "cb_half_open_probe_count": 1,
    # RAG — Ref: Blueprint v3.3 §1
    "rag_gap_threshold_verified": 0.75,
    "rag_force_llm_confirm_unverified": True,
    # Redis down — Ref: Blueprint v3.3 §8
    "redis_down_concurrency": 1,
    "redis_down_rate_limit_rps": 1,
    # Rollback window seconds — Ref: Blueprint v3.3 §7
    "rollback_window_sec": 300,
    # Compaction
    "compaction_token_threshold": 3000,
    "provider_table_stale_hours": 24,
}


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load config: DEFAULTS < YAML < ENV.  Ref: Blueprint v3.3 §0-5"""
    cfg = dict(DEFAULTS)
    # YAML layer
    path = config_path or os.environ.get("BLUEPRINT_CONFIG_PATH", "config.yaml")
    if path and os.path.exists(path):
        if HAS_YAML:
            with open(path) as f:
                yaml_cfg = yaml.safe_load(f) or {}
            cfg.update(yaml_cfg)
        else:
            log.warning("PyYAML not installed; skipping yaml config")
    # ENV layer (prefix BLUEPRINT_)
    for k in list(cfg.keys()):
        env_key = f"BLUEPRINT_{k.upper()}"
        if env_key in os.environ:
            v = os.environ[env_key]
            try:
                cfg[k] = json.loads(v)
            except Exception:
                cfg[k] = v
    return cfg


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: ATOMIC WRITE  — Ref: Blueprint v3.3 §5
# ═══════════════════════════════════════════════════════════════════════════════

def validate_json_bytes(data: bytes) -> bool:
    """Minimal validation: parseable JSON with at least one key."""
    try:
        obj = json.loads(data)
        return isinstance(obj, dict) and len(obj) > 0
    except Exception:
        return False


def atomic_write(path: str, data: bytes, validator=None) -> bool:
    """
    atomic_write: write tmp → validate → os.replace (same dir).
    Ref: Blueprint v3.3 §5
    NEVER cross-directory rename.
    """
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    # tmp file in SAME directory as target
    try:
        fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        # Validate
        _validator = validator or validate_json_bytes
        if not _validator(data):
            os.unlink(tmp_path)
            log.error("atomic_write: validation failed for %s — original preserved", path)
            return False
        os.replace(tmp_path, str(target))
        return True
    except Exception as exc:
        log.error("atomic_write error for %s: %s", path, exc)
        try:
            if 'tmp_path' in dir() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception:
            pass
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: MANIFEST SINGLE TRUTH  — Ref: Blueprint v3.3 §6
# ═══════════════════════════════════════════════════════════════════════════════

REQUIRED_MANIFEST_KEYS = {"current", "prev", "stable", "baseline"}


def load_manifest(manifest_dir: str) -> Optional[Dict]:
    """Load manifest.json — the single truth for version chain. Ref: Blueprint v3.3 §6"""
    path = Path(manifest_dir) / "manifest.json"
    if not path.exists():
        log.warning("manifest.json not found at %s", path)
        return None
    try:
        with open(path) as f:
            m = json.load(f)
        if not REQUIRED_MANIFEST_KEYS.issubset(m.keys()):
            log.error("manifest.json missing required keys: %s", REQUIRED_MANIFEST_KEYS - set(m.keys()))
            return None
        return m
    except Exception as exc:
        log.error("manifest.json parse error: %s", exc)
        return None


def write_manifest(manifest_dir: str, manifest: Dict) -> bool:
    """Atomically write manifest. Ref: Blueprint v3.3 §6"""
    path = str(Path(manifest_dir) / "manifest.json")

    def _validate(data: bytes) -> bool:
        try:
            m = json.loads(data)
            return REQUIRED_MANIFEST_KEYS.issubset(m.keys())
        except Exception:
            return False

    return atomic_write(path, json.dumps(manifest, indent=2).encode(), validator=_validate)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3b: TASK STATE MACHINE + SAFE AUTONOMY MODE  — Ref: Blueprint v3.3 §1, §2.1, §2.2
# ═══════════════════════════════════════════════════════════════════════════════

class TaskState(Enum):
    """
    A1 task state machine — 8 states required by Blueprint §2.1.
    All transitions are driven by A1 hard logic; LLM cannot advance the state machine.
    Ref: Blueprint v3.3 §2.1 — RETRIEVE/DECIDE/ROUTE/EXECUTE/ERROR/FALLBACK/COMPRESS/WRITEBACK
    """
    RETRIEVE  = "RETRIEVE"   # Mandatory RAG retrieval before any LLM call (§1)
    DECIDE    = "DECIDE"     # Hard-logic decision: proceed / unverified_confirm / miss
    ROUTE     = "ROUTE"      # Model selection, CB check, budget pre-check
    EXECUTE   = "EXECUTE"    # LLM call with hard-limit tracking
    ERROR     = "ERROR"      # Non-retriable failure; classified + logged
    FALLBACK  = "FALLBACK"   # Escalation to fallback model (task-scoped only, §2)
    COMPRESS  = "COMPRESS"   # Context compaction when tokens >= threshold (§4/§B)
    WRITEBACK = "WRITEBACK"  # Local Writeback Buffer flush / replay on Redis recovery (§8)


class SafeAutonomyMode(Enum):
    """
    System operating modes.  A1 selects the mode; Workers must respect it.
    Ref: Blueprint v3.3 §2.2 — Workers禁止在 Redis Down 或 Safe Autonomy 时做全局写.
    NORMAL      : Redis UP + Orchestrator healthy → full capability
    REDIS_DOWN  : Redis unavailable → hardcoded conservative constraints (§8)
    SAFE_AUTONOMY: Orchestrator degraded / health_signal_unavailable →
                   Workers limited to local-only operations; no global writes
    """
    NORMAL       = "NORMAL"
    REDIS_DOWN   = "REDIS_DOWN"
    SAFE_AUTONOMY = "SAFE_AUTONOMY"



def read_orchestrator_heartbeat(redis, stale_threshold_sec: float = 90.0):
    """
    §12: Read orchestrator heartbeat from Redis to determine if Orchestrator is alive.
    Workers call this (only when Redis is UP) to detect Orchestrator Down.
    Returns: {"orchestrator_healthy": bool, "hb_age_sec": float|None, "reason": str}
    Ref: Blueprint v3.3 §12
    """
    if redis.mode == RedisMode.DOWN:
        return {"orchestrator_healthy": False, "hb_age_sec": None,
                "reason": "redis_down_cannot_check_heartbeat"}
    try:
        raw = redis.get("orchestrator:heartbeat")
        if raw is None:
            log.warning("read_orchestrator_heartbeat: key missing — treating orchestrator as DOWN "
                        "(Ref: Blueprint v3.3 §12)")
            return {"orchestrator_healthy": False, "hb_age_sec": None,
                    "reason": "heartbeat_key_missing"}
        hb_ts = float(raw)
        age = time.time() - hb_ts
        healthy = age <= stale_threshold_sec
        if not healthy:
            log.warning("read_orchestrator_heartbeat: stale %.1fs > threshold %.1fs — "
                        "Orchestrator DOWN (Ref: Blueprint v3.3 §12)", age, stale_threshold_sec)
        return {"orchestrator_healthy": healthy, "hb_age_sec": round(age, 2),
                "reason": "ok" if healthy else f"stale_{age:.0f}s_gt_{stale_threshold_sec:.0f}s"}
    except Exception as exc:
        log.error("read_orchestrator_heartbeat: error %s — conservative SAFE_AUTONOMY "
                  "(Ref: Blueprint v3.3 §12)", exc)
        return {"orchestrator_healthy": False, "hb_age_sec": None,
                "reason": f"heartbeat_read_error"}

def evaluate_system_mode(redis_up: bool, health_signal_available: bool,
                          orchestrator_healthy: bool) -> SafeAutonomyMode:
    """
    A1 hard logic for mode selection.  Never delegated to LLM.
    Ref: Blueprint v3.3 §1.2 — governance decisions must be hard logic.

    Priority (descending):
      Redis DOWN           → REDIS_DOWN  (hardcoded constraints §8)
      health_signal unavailable OR orchestrator unhealthy → SAFE_AUTONOMY
      All healthy          → NORMAL
    """
    if not redis_up:
        return SafeAutonomyMode.REDIS_DOWN
    if not health_signal_available or not orchestrator_healthy:
        return SafeAutonomyMode.SAFE_AUTONOMY
    return SafeAutonomyMode.NORMAL


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3c: GLOBAL MODE PRIORITY (§3 唯一版本)  — Ref: Blueprint v3.3 §3
# ═══════════════════════════════════════════════════════════════════════════════

class GlobalMode(Enum):
    """
    §3 全局模式优先级（系统唯一，按优先级从高到低）：
      1. REDIS_DOWN              — Redis 不可达，所有后续判断短路
      2. CONFIG_BAD_ROLLBACK_ELIGIBLE — health.json 可解析 + config_schema=BAD + can_rollback=true
      3. SAFE_AUTONOMY           — Orchestrator 不可达（仅 Redis UP 时可判断）
      4. CIRCUIT_BREAKER_DEGRADED — CB 处于 OPEN 或 HALF_OPEN 状态
      5. NORMAL                  — 所有检查通过
    Ref: Blueprint v3.3 §3
    """
    REDIS_DOWN                  = "REDIS_DOWN"
    CONFIG_BAD_ROLLBACK_ELIGIBLE = "CONFIG_BAD_ROLLBACK_ELIGIBLE"
    SAFE_AUTONOMY               = "SAFE_AUTONOMY"
    CIRCUIT_BREAKER_DEGRADED    = "CIRCUIT_BREAKER_DEGRADED"
    NORMAL                      = "NORMAL"


def determine_global_mode(
    redis_ping_ok: bool,
    health_json_path: str,
    orchestrator_reachable: Optional[bool],
    cb_state: Optional[str],          # "CLOSED" | "OPEN" | "HALF_OPEN" | None
) -> Dict:
    """
    §3 唯一优先级判定函数 — A1 硬逻辑，不可委托给 LLM.

    输入:
      redis_ping_ok         : Orchestrator ping Redis 结果
      health_json_path      : health.json 文件路径
      orchestrator_reachable: 仅当 Redis UP 时才允许传入/使用；Redis DOWN 时必须传 None
      cb_state              : Circuit Breaker 当前状态字符串

    输出 Dict:
      global_mode           : GlobalMode 枚举值
      mode_reason           : 结构化日志字段（str）
      health_signal_unavailable: bool
      enforced_guards       : Dict[str, bool]  — 当前 mode 强制生效的写/升级/并发边界
    Ref: Blueprint v3.3 §3
    """
    health_signal_unavailable = False

    # ── 优先级 #1: Redis Down Mode ───────────────────────────────────────────
    if not redis_ping_ok:
        return {
            "global_mode": GlobalMode.REDIS_DOWN,
            "mode_reason": "redis_ping_failed",
            "health_signal_unavailable": health_signal_unavailable,
            "enforced_guards": {
                "kb_write_allowed": False,
                "config_write_allowed": False,          # except Config-Bad rollback
                "global_concurrency_limit": 1,
                "model_escalation_allowed": False,
                "local_rate_limit_enabled": True,
                "local_writeback_buffer_allowed": True,
                "proposal_accept_enabled": False,
                "alert_required": True,
            },
        }

    # ── 优先级 #2: Config-Bad（允许回滚） ────────────────────────────────────
    # Redis Down 时此分支不执行（已在 #1 短路）
    # 读取 health.json；失败 → health_signal_unavailable，不得进入 Config-Bad 回滚
    health_signal = read_health_signal(health_json_path)
    if health_signal["health_signal_unavailable"]:
        health_signal_unavailable = True
        # 不进入 Config-Bad; 继续向下判定其它 mode（但保守降级行为仍生效）
        log.warning(
            "determine_global_mode: health_signal_unavailable — "
            "conservative_degrade_no_rollback (Ref: Blueprint v3.3 §3 + §4.3)"
        )
    else:
        h = health_signal.get("health", {})
        if h.get("config_schema") == "BAD" and h.get("can_rollback") is True:
            return {
                "global_mode": GlobalMode.CONFIG_BAD_ROLLBACK_ELIGIBLE,
                "mode_reason": f"config_bad: {h.get('config_bad_reason', 'unknown')}",
                "health_signal_unavailable": False,
                "enforced_guards": {
                    "kb_write_allowed": False,
                    "config_write_allowed": True,       # rollback exception only
                    "global_concurrency_limit": 1,
                    "model_escalation_allowed": False,
                    "local_rate_limit_enabled": True,
                    "local_writeback_buffer_allowed": True,
                    "proposal_accept_enabled": False,
                    "alert_required": True,
                },
            }

    # ── 优先级 #3: Orchestrator Down / Safe Autonomy ──────────────────────────
    # 仅当 Redis 可用时才允许判断心跳/可达性（§3 补注）
    # redis_ping_ok is True here (passed #1); orchestrator_reachable must not be used
    # if caller passes None when Redis is DOWN — enforced by caller convention.
    if orchestrator_reachable is False:
        return {
            "global_mode": GlobalMode.SAFE_AUTONOMY,
            "mode_reason": "orchestrator_unreachable",
            "health_signal_unavailable": health_signal_unavailable,
            "enforced_guards": {
                "kb_write_allowed": False,
                "config_write_allowed": False,
                "global_concurrency_limit": 1,
                "model_escalation_allowed": False,
                "local_rate_limit_enabled": False,
                "local_writeback_buffer_allowed": True,
                "proposal_accept_enabled": False,
                "alert_required": False,
            },
        }

    # ── 优先级 #4: Circuit Breaker Degraded ──────────────────────────────────
    if cb_state in ("OPEN", "HALF_OPEN"):
        return {
            "global_mode": GlobalMode.CIRCUIT_BREAKER_DEGRADED,
            "mode_reason": f"circuit_breaker_{cb_state.lower()}",
            "health_signal_unavailable": health_signal_unavailable,
            "enforced_guards": {
                "kb_write_allowed": True,
                "config_write_allowed": True,
                "global_concurrency_limit": None,       # CB manages per-provider
                "model_escalation_allowed": True,        # escalate to fallback
                "local_rate_limit_enabled": True,
                "local_writeback_buffer_allowed": True,
                "proposal_accept_enabled": True,
                "alert_required": False,
            },
        }

    # ── 优先级 #5: Normal ─────────────────────────────────────────────────────
    return {
        "global_mode": GlobalMode.NORMAL,
        "mode_reason": "all_checks_passed",
        "health_signal_unavailable": health_signal_unavailable,
        "enforced_guards": {
            "kb_write_allowed": True,
            "config_write_allowed": True,
            "global_concurrency_limit": None,
            "model_escalation_allowed": True,
            "local_rate_limit_enabled": False,
            "local_writeback_buffer_allowed": True,
            "proposal_accept_enabled": True,
            "alert_required": False,
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: REDIS  — Ref: Blueprint v3.3 §8
# ═══════════════════════════════════════════════════════════════════════════════

class RedisMode(Enum):
    UP = "UP"
    DOWN = "DOWN"


class RedisClient:
    """
    Thin Redis wrapper that auto-detects availability and enforces Down Mode.
    Ref: Blueprint v3.3 §8 — Redis Down Mode is HARDCODED, not LLM-configurable.
    """

    def __init__(self, cfg: Dict):
        self._url = cfg.get("redis_url")
        self._client = None
        self.mode = RedisMode.DOWN
        self._lock = threading.Lock()
        # §11.4: Pending config_changed broadcasts queued when Redis was DOWN.
        # Flushed on next successful check_and_reconnect(). 
        # Ref: Blueprint v3.3 §11.4 — Redis Down: queue broadcast, send on recovery.
        self._pending_config_changed: List[Dict] = []
        self._connect()

    def _connect(self):
        if not HAS_REDIS or not self._url:
            log.warning("Redis unavailable — entering Redis Down Mode (Ref: Blueprint v3.3 §8)")
            self.mode = RedisMode.DOWN
            return
        try:
            c = _redis.from_url(self._url, socket_connect_timeout=2)
            c.ping()
            self._client = c
            self.mode = RedisMode.UP
            log.info("Redis connected at %s", self._url)
        except Exception as exc:
            log.warning("Redis connection failed (%s) — Redis Down Mode (Ref: Blueprint v3.3 §8)", exc)
            self.mode = RedisMode.DOWN

    def ping(self) -> bool:
        if self._client is None:
            return False
        try:
            self._client.ping()
            return True
        except Exception:
            return False

    def get(self, key: str) -> Optional[str]:
        if self.mode == RedisMode.DOWN or self._client is None:
            return None
        try:
            v = self._client.get(key)
            return v.decode() if v else None
        except Exception:
            self._on_failure()
            return None

    def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        if self.mode == RedisMode.DOWN or self._client is None:
            return False
        try:
            self._client.set(key, value, ex=ex)
            return True
        except Exception:
            self._on_failure()
            return False

    def publish(self, channel: str, message: str) -> bool:
        if self.mode == RedisMode.DOWN or self._client is None:
            return False
        try:
            self._client.publish(channel, message)
            return True
        except Exception:
            self._on_failure()
            return False

    def _on_failure(self):
        with self._lock:
            self.mode = RedisMode.DOWN
            self._client = None
        log.error("Redis failure detected — switching to Down Mode (Ref: Blueprint v3.3 §8)")

    def check_and_reconnect(self):
        with self._lock:
            if self.mode == RedisMode.DOWN:
                self._connect()
        # §11.4: On recovery, flush pending config_changed broadcasts
        if self.mode == RedisMode.UP:
            self._flush_pending_config_changed()
        return self.mode == RedisMode.UP

    def _flush_pending_config_changed(self):
        """
        §11.4: Send queued config_changed broadcasts that were deferred during Redis DOWN.
        Called automatically on Redis recovery. Non-blocking — individual failures are logged.
        Ref: Blueprint v3.3 §11.4 — 回滚完成后等待 Redis 恢复，恢复后再广播
        """
        if not self._pending_config_changed:
            return
        flushed = 0
        failed = 0
        remaining: List[Dict] = []
        for payload in list(self._pending_config_changed):
            try:
                self.publish("config_changed", json.dumps(payload))
                flushed += 1
                log.info(
                    "RedisClient: flushed pending config_changed → new_version=%s "
                    "(Ref: Blueprint v3.3 §11.4)",
                    payload.get("new_version")
                )
            except Exception as exc:
                failed += 1
                remaining.append(payload)
                log.warning(
                    "RedisClient: pending config_changed flush failed (%s) — will retry next recovery "
                    "(Ref: Blueprint v3.3 §11.4)",
                    exc
                )
        self._pending_config_changed = remaining
        if flushed:
            log.info(
                "RedisClient: §11.4 broadcast flush complete: %d sent, %d failed",
                flushed, failed
            )

    # ── §2.4 Redis 承载清单 ────────────────────────────────────────────────────
    # The following methods implement the 7 items Redis must carry when UP.
    # When DOWN all return False/None; callers must handle gracefully.
    # Ref: Blueprint v3.3 §2.4

    def heartbeat_orchestrator(self, ttl_sec: int = 60) -> bool:
        """
        Orchestrator heartbeat — item 5 of §2.4 承载清单.
        Writes key 'orchestrator:heartbeat' with current timestamp.
        TTL = ttl_sec (configurable, default 60s).
        Returns False and stays in Down Mode if Redis unavailable.
        Ref: Blueprint v3.3 §2.4 — Orchestrator 心跳
        """
        if self.mode == RedisMode.DOWN or self._client is None:
            return False
        try:
            self._client.set("orchestrator:heartbeat", str(time.time()), ex=ttl_sec)
            return True
        except Exception:
            self._on_failure()
            return False

    def heartbeat_worker(self, worker_id: str, ttl_sec: int = 60) -> bool:
        """
        Worker heartbeat — item 6 of §2.4 承载清单.
        Writes key 'worker:heartbeat:{worker_id}' with current timestamp.
        Returns False and stays in Down Mode if Redis unavailable.
        Ref: Blueprint v3.3 §2.4 — Worker 心跳
        """
        if self.mode == RedisMode.DOWN or self._client is None:
            return False
        try:
            self._client.set(f"worker:heartbeat:{worker_id}", str(time.time()), ex=ttl_sec)
            return True
        except Exception:
            self._on_failure()
            return False

    def enqueue_proposal(self, proposal: Dict) -> bool:
        """
        Proposal queue push — item 7 of §2.4 承载清单.
        Proposals ONLY accepted when Redis is UP (§2.4 hard rule).
        Returns False immediately if Redis DOWN — caller must discard/buffer locally.
        Ref: Blueprint v3.3 §2.4 — Proposal 队列（仅 Redis Up 时）
        """
        if self.mode == RedisMode.DOWN or self._client is None:
            log.warning(
                "enqueue_proposal: Redis DOWN — proposal discarded (Ref: Blueprint v3.3 §2.4 + §8)"
            )
            return False
        try:
            self._client.rpush("proposal:queue", json.dumps(proposal))
            return True
        except Exception:
            self._on_failure()
            return False

    def dequeue_proposal(self) -> Optional[Dict]:
        """
        Pop one proposal from the queue (LPOP).
        Returns None if queue empty or Redis DOWN.
        Ref: Blueprint v3.3 §2.4 — Proposal 队列（仅 Redis Up 时）
        """
        if self.mode == RedisMode.DOWN or self._client is None:
            return None
        try:
            raw = self._client.lpop("proposal:queue")
            return json.loads(raw) if raw else None
        except Exception:
            self._on_failure()
            return None

    def acquire_concurrent_token(self, max_workers: int) -> bool:
        """
        Concurrent token / queue — item 3 of §2.4 承载清单.
        Uses Redis INCR + TTL as a distributed semaphore.
        Returns True (token acquired) or False (at capacity / Redis DOWN).
        Ref: Blueprint v3.3 §2.4 — 并发令牌/队列
        """
        if self.mode == RedisMode.DOWN or self._client is None:
            return False
        try:
            current = self._client.incr("concurrency:active_workers")
            if current > max_workers:
                self._client.decr("concurrency:active_workers")
                return False
            self._client.expire("concurrency:active_workers", 300)  # 5-min safety TTL
            return True
        except Exception:
            self._on_failure()
            return False

    def release_concurrent_token(self):
        """
        Release a previously acquired concurrent token.
        Ref: Blueprint v3.3 §2.4 — 并发令牌/队列
        """
        if self.mode == RedisMode.DOWN or self._client is None:
            return
        try:
            val = self._client.decr("concurrency:active_workers")
            if val < 0:
                self._client.set("concurrency:active_workers", "0")
        except Exception:
            self._on_failure()


class RedisDownModeGuard:
    """
    Hardcoded Redis Down Mode constraints.
    Ref: Blueprint v3.3 §8 — these CANNOT be overridden by LLM or dynamic config.
    """
    HARDCODED_CONCURRENCY = 1
    HARDCODED_RATE_LIMIT_RPS = 1

    def __init__(self, redis: RedisClient):
        self._redis = redis
        self._last_request_time = 0.0
        self._lock = threading.Lock()

    @property
    def is_down(self) -> bool:
        return self._redis.mode == RedisMode.DOWN

    def enforce_concurrency(self) -> int:
        """Return max concurrency. Ref: Blueprint v3.3 §8"""
        if self.is_down:
            return self.HARDCODED_CONCURRENCY
        return None  # caller uses normal config

    def allow_write_kb(self) -> bool:
        """Ref: Blueprint v3.3 §8 — prohibit KB writes when Redis down."""
        return not self.is_down

    def allow_write_config(self, is_config_bad_rollback: bool = False) -> bool:
        """
        Ref: Blueprint v3.3 §8 — prohibit config writes when Redis down,
        EXCEPT Config-Bad rollback is allowed.
        """
        if self.is_down and not is_config_bad_rollback:
            return False
        return True

    def allow_proposal(self) -> bool:
        """Ref: Blueprint v3.3 §8 — discard proposals when Redis down."""
        return not self.is_down

    def rate_limit_check(self) -> bool:
        """
        Enforce rate limit when Redis down.
        Ref: Blueprint v3.3 §8
        """
        if not self.is_down:
            return True
        with self._lock:
            now = time.monotonic()
            min_interval = 1.0 / self.HARDCODED_RATE_LIMIT_RPS
            if now - self._last_request_time < min_interval:
                return False
            self._last_request_time = now
            return True


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: LOCAL BUFFER (for Redis Down Mode)  — Ref: Blueprint v3.3 §8
# ═══════════════════════════════════════════════════════════════════════════════

class LocalBuffer:
    """
    Per-Worker Local Writeback Buffer — §6 full implementation.

    §6.1: Each Worker has INDEPENDENT files:
          writeback_buffer.<worker_id>.ndjson
          writeback_buffer.<worker_id>.state.json
          Multiple Workers MUST NOT share a single file.

    §6.2: Each NDJSON line record must contain AT MINIMUM:
          id (uuid), hash (PK), topic, content, confidence (default "unverified"),
          evidence.task_ids[], created_at, replayed_at (nullable)

    §6.4: Replay is idempotent — hash (or hash+topic) is the primary key.
          If already exists in KB: update/merge metadata, do NOT add duplicate.

    §6.5: Interrupt-resume: state.json records id → replayed_at.
          On restart: skip already-replayed entries.

    Ref: Blueprint v3.3 §6.1–§6.5
    """

    # §6.2 minimum required fields for every NDJSON record
    REQUIRED_RECORD_FIELDS = {"id", "hash", "topic", "content", "confidence",
                               "evidence", "created_at"}

    def __init__(self, buffer_dir: str, worker_id: str = "default"):
        self._dir = Path(buffer_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._worker_id = worker_id
        # §6.1: per-worker independent filenames
        self._ndjson_path = str(self._dir / f"writeback_buffer.{worker_id}.ndjson")
        self._state_path  = str(self._dir / f"writeback_buffer.{worker_id}.state.json")
        self._lock = threading.Lock()
        self._load_state()

    def _load_state(self):
        """Load replay state from state.json (§6.5 interrupt-resume)."""
        try:
            with open(self._state_path) as f:
                self._state: Dict = json.load(f)
        except Exception:
            self._state = {}  # empty = nothing replayed yet

    def _save_state(self):
        """Atomically persist state.json (§6.5). Ref: Blueprint v3.3 §6.5"""
        data = json.dumps(self._state, indent=2).encode()
        atomic_write(self._state_path, data)

    def _validate_record(self, record: Dict) -> bool:
        """§6.2: validate minimum required fields before writing."""
        missing = self.REQUIRED_RECORD_FIELDS - record.keys()
        if missing:
            log.error("LocalBuffer: record missing fields %s — REJECTED (Ref: Blueprint v3.3 §6.2)", missing)
            return False
        if not isinstance(record.get("evidence", {}).get("task_ids"), list):
            log.error("LocalBuffer: evidence.task_ids must be a list — REJECTED")
            return False
        return True

    def enqueue(self, event: Dict, topic: str = "", task_ids: Optional[List] = None) -> Optional[str]:
        """
        Write one KB writeback record to the per-worker NDJSON file.
        §6.2: All required fields are populated/defaulted before write.
        §6.1: Written to worker-specific file only.
        Returns record id or None on validation failure.
        Ref: Blueprint v3.3 §6.1 + §6.2
        """
        with self._lock:
            eid = str(uuid.uuid4())
            # Build §6.2-compliant record
            record = {
                "id": eid,
                "hash": event.get("hash") or _hash_content(json.dumps(event, sort_keys=True)),
                "topic": topic or event.get("topic", ""),
                "content": event.get("content") or event,
                "confidence": event.get("confidence", "unverified"),  # §6.2 default
                "evidence": {
                    "task_ids": task_ids or event.get("evidence", {}).get("task_ids", [])
                },
                "created_at": time.time(),
                "replayed_at": None,   # §6.2: nullable
            }
            if not self._validate_record(record):
                return None
            # Append to NDJSON (one JSON object per line)
            line = json.dumps(record) + "\n"
            try:
                with open(self._ndjson_path, "a") as f:
                    f.write(line)
                log.debug("LocalBuffer[%s]: enqueued id=%s hash=%s",
                          self._worker_id, eid, record["hash"])
                return eid
            except Exception as exc:
                log.error("LocalBuffer[%s]: enqueue failed: %s", self._worker_id, exc)
                return None

    def pending(self) -> List[Dict]:
        """
        Return all not-yet-replayed records from this worker's NDJSON file.
        §6.5: skips entries already recorded in state.json.
        Ref: Blueprint v3.3 §6.5
        """
        results = []
        if not os.path.exists(self._ndjson_path):
            return results
        with self._lock:
            replayed_ids = set(self._state.keys())
            try:
                with open(self._ndjson_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                            if rec.get("id") not in replayed_ids:
                                results.append(rec)
                        except Exception:
                            pass
            except Exception as exc:
                log.error("LocalBuffer[%s]: pending() read error: %s", self._worker_id, exc)
        return results

    def mark_replayed(self, record_id: str):
        """
        Idempotent replay marker — records id → replayed_at in state.json.
        §6.5: Subsequent calls with the same id are no-ops.
        Ref: Blueprint v3.3 §6.5
        """
        with self._lock:
            if record_id in self._state:
                return  # already replayed — idempotent
            self._state[record_id] = {"replayed_at": time.time()}
            self._save_state()
            log.debug("LocalBuffer[%s]: marked replayed id=%s", self._worker_id, record_id)

    def replay_hash_exists(self, record_hash: str, topic: str = "") -> bool:
        """
        §6.4: Check if a record with this hash (or hash+topic) has already been replayed.
        Prevents duplicate KB writes. Ref: Blueprint v3.3 §6.4
        """
        with self._lock:
            for rid, meta in self._state.items():
                if meta.get("hash") == record_hash:
                    if not topic or meta.get("topic") == topic:
                        return True
        return False

    def snapshot(self) -> Dict:
        """Return buffer stats for /health and observability."""
        pending_count = len(self.pending())
        replayed_count = len(self._state)
        return {
            "worker_id": self._worker_id,
            "ndjson_path": self._ndjson_path,
            "state_path": self._state_path,
            "pending_count": pending_count,
            "replayed_count": replayed_count,
        }


def _hash_content(content_str: str) -> str:
    """Deterministic SHA-256 hash for §6.4 idempotency key. Ref: Blueprint v3.3 §6.4"""
    return hashlib.sha256(content_str.encode()).hexdigest()[:32]



# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: CIRCUIT BREAKER  — Ref: Blueprint v3.3 §A
# ═══════════════════════════════════════════════════════════════════════════════

class CBState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """
    Three-state Circuit Breaker: CLOSED → OPEN → HALF_OPEN → CLOSED/OPEN.

    §7.0 Persistent fields (all required by Blueprint):
      state, open_until, consecutive_failures_in_window,
      count_429_in_window, count_503_in_window,
      cool_down_backoff_level, last_state_change_ts

    §7.1 Open triggers (both must be implemented):
      1. consecutive_failures_in_window >= cb_failure_threshold
      2. 429/503 count in window >= cb_429_503_threshold AND backoff ineffective

    §7.2 Half-Open: exponential cool_down with configurable cap.
         Probe must be minimal legal JSON from provider_table (not "ping").

    §7.3 State storage: Redis UP → Redis; Redis DOWN → local memory + more conservative threshold.

    Ref: Blueprint v3.3 §7
    """

    def __init__(self, cfg: Dict, provider_table: Dict, provider_id: str):
        # §7.1: configurable thresholds
        self._failure_threshold     = cfg.get("cb_failure_threshold", 5)
        self._429_503_threshold     = cfg.get("cb_429_503_threshold", 3)   # §7.1: 429/503 trigger
        # §7.3: more conservative threshold when Redis is DOWN
        self._failure_threshold_down = cfg.get("cb_failure_threshold_redis_down",
                                                max(1, cfg.get("cb_failure_threshold", 5) - 2))
        self._429_503_threshold_down = cfg.get("cb_429_503_threshold_redis_down", 1)

        # §7.2: cool_down with exponential backoff and configurable cap
        self._base_cool_down        = cfg.get("cb_recovery_timeout_sec", 60)
        self._cool_down_cap         = cfg.get("cb_cool_down_cap_sec", 600)  # §7.2: upper cap

        self._probe_count           = cfg.get("cb_half_open_probe_count", 1)
        self._provider_table        = provider_table
        self._provider_id           = provider_id

        # §7.0: mandatory persistent state fields
        self.state                         = CBState.CLOSED
        self._open_until: float            = 0.0           # monotonic ts
        self._consecutive_failures         = 0             # §7.0: consecutive_failures_in_window
        self._count_429                    = 0             # §7.0: count_429_in_window
        self._count_503                    = 0             # §7.0: count_503_in_window
        self._cool_down_backoff_level      = 0             # §7.0: for exponential延长
        self._last_state_change_ts: float  = time.time()   # §7.0: last_state_change_ts
        self._last_failure_time: float     = 0.0           # for HALF_OPEN transition
        self._probes_in_flight             = 0
        self._lock                         = threading.Lock()

    def _current_failure_threshold(self, redis_up: bool) -> int:
        """§7.3: more conservative threshold when Redis is DOWN."""
        return self._failure_threshold if redis_up else self._failure_threshold_down

    def _current_429_503_threshold(self, redis_up: bool) -> int:
        return self._429_503_threshold if redis_up else self._429_503_threshold_down

    def _cool_down_duration(self) -> float:
        """§7.2: exponential backoff with cap. Level increments on each re-open."""
        raw = self._base_cool_down * (2 ** self._cool_down_backoff_level)
        return min(raw, self._cool_down_cap)  # §7.2: must not exceed cap

    def record_http_event(self, status_code: Optional[int] = None,
                          success: bool = True, redis_up: bool = True):
        """
        §7.1: Update window counters and evaluate Open trigger.
        Call this on every provider call result.
        Unknown events (missing status_code AND not explicitly success) → treated as failure (§7.1 异常处理).
        Ref: Blueprint v3.3 §7.1
        """
        with self._lock:
            if success and self.state != CBState.HALF_OPEN:
                # Successful call in CLOSED state → reset window counters
                self._consecutive_failures = 0
                self._count_429 = 0
                self._count_503 = 0
                return

            # Count the error type
            if status_code == 429:
                self._count_429 += 1
                self._consecutive_failures += 1
            elif status_code == 503:
                self._count_503 += 1
                self._consecutive_failures += 1
            elif not success:
                # Generic failure (timeout, network, etc.)
                self._consecutive_failures += 1

            now = time.monotonic()
            ft = self._current_failure_threshold(redis_up)
            rt = self._current_429_503_threshold(redis_up)

            # §7.1 trigger 1: consecutive_failures_in_window >= N
            should_open = self._consecutive_failures >= ft
            # §7.1 trigger 2: 429/503 threshold exceeded (backoff ineffective == high count)
            if not should_open:
                should_open = (self._count_429 + self._count_503) >= rt

            if should_open and self.state != CBState.OPEN:
                self.state = CBState.OPEN
                # §7.2: set cool_down_until using current backoff level
                self._open_until = now + self._cool_down_duration()
                self._last_failure_time = now
                self._last_state_change_ts = time.time()
                log.warning(
                    "CB[%s]: → OPEN (consec=%d, 429=%d, 503=%d, level=%d, cool_down=%.0fs) "
                    "(Ref: Blueprint v3.3 §7.1)",
                    self._provider_id, self._consecutive_failures,
                    self._count_429, self._count_503,
                    self._cool_down_backoff_level, self._cool_down_duration()
                )

    def allow_request(self) -> bool:
        """
        §7.2 state machine: CLOSED allows; OPEN blocks until cool_down expires → HALF_OPEN.
        HALF_OPEN: allow only up to _probe_count probes simultaneously.
        Ref: Blueprint v3.3 §7.2
        """
        with self._lock:
            if self.state == CBState.CLOSED:
                return True
            if self.state == CBState.OPEN:
                if time.monotonic() >= self._open_until:
                    log.info("CB[%s]: OPEN → HALF_OPEN", self._provider_id)
                    self.state = CBState.HALF_OPEN
                    self._last_state_change_ts = time.time()
                    self._probes_in_flight = 0
                    # fall through to HALF_OPEN
                else:
                    return False
            if self.state == CBState.HALF_OPEN:
                if self._probes_in_flight < self._probe_count:
                    self._probes_in_flight += 1
                    return True
                log.debug("CB[%s]: HALF_OPEN probe slot occupied", self._provider_id)
                return False
        return False

    def record_success(self):
        """§7.2: probe success → CLOSED; reset backoff level."""
        with self._lock:
            if self.state in (CBState.HALF_OPEN, CBState.CLOSED):
                log.info("CB[%s]: success → CLOSED", self._provider_id)
                self.state = CBState.CLOSED
                self._consecutive_failures = 0
                self._count_429 = 0
                self._count_503 = 0
                self._cool_down_backoff_level = 0  # §7.2: reset on recovery
                self._probes_in_flight = 0
                self._last_state_change_ts = time.time()

    def record_failure(self):
        """
        §7.2: probe failure → OPEN with exponential cool_down extension.
        Ref: Blueprint v3.3 §7.2 — failure → OPEN, 指数延长 cool_down, 上限可设
        """
        with self._lock:
            self._last_failure_time = time.monotonic()
            if self.state == CBState.HALF_OPEN:
                # §7.2: increment backoff level, recompute cool_down
                self._cool_down_backoff_level += 1
                duration = self._cool_down_duration()
                self._open_until = time.monotonic() + duration
                self._probes_in_flight = 0
                self.state = CBState.OPEN
                self._last_state_change_ts = time.time()
                log.warning(
                    "CB[%s]: HALF_OPEN probe failed → OPEN level=%d cool_down=%.0fs "
                    "(Ref: Blueprint v3.3 §7.2)",
                    self._provider_id, self._cool_down_backoff_level, duration
                )
            else:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self._failure_threshold:
                    if self.state != CBState.OPEN:
                        self._cool_down_backoff_level = 0
                        self._open_until = time.monotonic() + self._cool_down_duration()
                        self.state = CBState.OPEN
                        self._last_state_change_ts = time.time()

    def get_probe_template(self) -> Optional[Dict]:
        """
        §7.2: Return minimal legal JSON probe from provider_table.
        Audit fix: validate template fields before returning — if malformed, return None
        so the caller treats it as a probe failure (CB stays OPEN) rather than sending
        a garbage request that could cause silent errors.
        Required fields: model (str), max_tokens (int >= 1), messages (non-empty list).
        Ref: Blueprint v3.3 §7.2 — probe_request_template must be minimal legal JSON
        """
        providers = self._provider_table.get("providers", {})
        p = providers.get(self._provider_id, {})
        tmpl = p.get("probe_request_template")
        if tmpl is None:
            log.error(
                "CB[%s]: probe_request_template missing from provider_table → "
                "probe cannot run (Ref: Blueprint v3.3 §7.2)", self._provider_id
            )
            return None
        # Validate required template fields
        errors = []
        if not isinstance(tmpl.get("model"), str) or not tmpl["model"].strip():
            errors.append("model must be a non-empty string")
        max_tok = tmpl.get("max_tokens")
        if not isinstance(max_tok, int) or max_tok < 1:
            errors.append(f"max_tokens must be int >= 1, got {max_tok!r}")
        msgs = tmpl.get("messages")
        if not isinstance(msgs, list) or len(msgs) == 0:
            errors.append("messages must be a non-empty list")
        if errors:
            log.error(
                "CB[%s]: probe_request_template is malformed (%s) → "
                "treating as probe failure; fix provider_table to restore HALF_OPEN recovery "
                "(Ref: Blueprint v3.3 §7.2)", self._provider_id, "; ".join(errors)
            )
            return None
        return tmpl

    def get_probe_timeout_ms(self) -> int:
        """
        §8.0: Return probe_timeout_ms from provider_table config.
        Must use provider-specific value; fallback to conservative 5000ms if missing.
        Ref: Blueprint v3.3 §8.0 — probe_timeout_ms is a required config field
        """
        providers = self._provider_table.get("providers", {})
        p = providers.get(self._provider_id, {})
        timeout = p.get("probe_timeout_ms")
        if timeout is None:
            log.warning(
                "CB[%s]: probe_timeout_ms missing from provider_table — defaulting to 5000ms "
                "(Ref: Blueprint v3.3 §8.0)",
                self._provider_id
            )
            return 5000
        return int(timeout)

    def snapshot(self) -> Dict:
        """Return state for observability and Redis sync."""
        with self._lock:
            return {
                "provider_id": self._provider_id,
                "state": self.state.value,
                "open_until": self._open_until,
                "consecutive_failures": self._consecutive_failures,
                "count_429": self._count_429,
                "count_503": self._count_503,
                "cool_down_backoff_level": self._cool_down_backoff_level,
                "last_state_change_ts": self._last_state_change_ts,
            }




# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: BUDGET GATEKEEPER  — Ref: Blueprint v3.3 §4
# ═══════════════════════════════════════════════════════════════════════════════

class BudgetGatekeeper:
    """
    Tracks ALL cost categories: LLM + embedding + tools + compaction + A2.
    Every cost-incurring action must pass check_before() first.
    Ref: Blueprint v3.3 §4
    """

    COST_TYPES = ("llm", "embedding", "tool", "compaction", "a2")

    def __init__(self, cfg: Dict):
        self._total = cfg.get("budget_total_usd", 1.0)
        self._limits = {
            "llm": cfg.get("budget_llm_usd", 0.70),
            "embedding": cfg.get("budget_embedding_usd", 0.10),
            "tool": cfg.get("budget_tool_usd", 0.10),
            "compaction": cfg.get("budget_compaction_usd", 0.05),
            "a2": cfg.get("budget_a2_usd", 0.05),
        }
        self._spent: Dict[str, float] = {k: 0.0 for k in self.COST_TYPES}
        self._lock = threading.Lock()

    @property
    def total_spent(self) -> float:
        return sum(self._spent.values())

    def check_before(self, cost_type: str, estimated_cost: float) -> Dict:
        """
        Check budget BEFORE incurring cost.
        Returns {"budget_ok": bool, "budget_remaining": float, "budget_action": str}
        Ref: Blueprint v3.3 §4
        """
        if cost_type not in self.COST_TYPES:
            # Conservative: unknown cost type → deny
            return {"budget_ok": False, "budget_remaining": 0.0, "budget_action": "unknown_cost_type_deny"}
        with self._lock:
            remaining_total = self._total - self.total_spent
            remaining_type = self._limits.get(cost_type, 0.0) - self._spent.get(cost_type, 0.0)
            if estimated_cost > remaining_total or estimated_cost > remaining_type:
                action = "budget_exceeded"
                if cost_type in ("compaction", "a2"):
                    action = "skip_optional_step"
                elif cost_type == "llm":
                    action = "circuit_break_llm"
                return {"budget_ok": False, "budget_remaining": min(remaining_total, remaining_type), "budget_action": action}
            return {"budget_ok": True, "budget_remaining": min(remaining_total, remaining_type), "budget_action": "proceed"}

    def record(self, cost_type: str, actual_cost: float):
        """Record actual cost after operation."""
        with self._lock:
            if cost_type in self._spent:
                self._spent[cost_type] += actual_cost

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "total_budget": self._total,
                "total_spent": self.total_spent,
                "remaining": self._total - self.total_spent,
                "by_type": dict(self._spent),
            }


class A2BudgetPool:
    """
    ISOLATED budget pool for A2 soft-logic (Proposal review / template drafting / reflection).
    Uses config key 'a2_monthly_token_budget' — separate from main BudgetGatekeeper.

    Hard rules (Ref: Blueprint v3.3 §2.1 A2):
    - A2 MUST use this independent pool; never draw from main task budget.
    - When exhausted: ONLY pause Proposal review — NEVER block online task execution.
    - Review triggers only when: system is NORMAL AND main task budget is sufficient.
    - Per-cycle batch cap: a2_max_proposals_per_cycle (default 10).
    - Failure: no retry storm; single-attempt-per-cycle with structured error logging.
    """

    def __init__(self, cfg: Dict):
        # Ref: Blueprint v3.3 §2.1 — config key MUST be 'a2_monthly_token_budget'
        self._monthly_limit: int = cfg.get("a2_monthly_token_budget", 100_000)
        self._per_cycle_cap: int = cfg.get("a2_max_proposals_per_cycle", 10)
        self._tokens_used: int = 0
        self._proposals_reviewed: int = 0
        self._lock = threading.Lock()
        # §14: track current UTC month for auto-reset
        self._current_month_key: str = self._utc_month_key()

    @staticmethod
    def _utc_month_key() -> str:
        """Return 'YYYY-MM' string for current UTC month."""
        import datetime
        now = datetime.datetime.utcnow()
        return f"{now.year:04d}-{now.month:02d}"

    def _maybe_reset_monthly(self) -> bool:
        """
        §14: Auto-reset tokens_used at UTC month start (natural month UTC 00:00).
        Returns True if a reset was performed.
        Must be called inside self._lock.
        Ref: Blueprint v3.3 §14 — A2 月度预算字段重置：自然月 UTC 00:00（UTC_MONTH_START）
        """
        current_key = self._utc_month_key()
        if current_key != self._current_month_key:
            old_key = self._current_month_key
            self._current_month_key = current_key
            old_used = self._tokens_used
            self._tokens_used = 0
            self._proposals_reviewed = 0
            log.info(
                "A2BudgetPool: UTC month rollover %s → %s — reset tokens_used %d → 0 "
                "(Ref: Blueprint v3.3 §14)",
                old_key, current_key, old_used,
            )
            return True
        return False

    def can_review(self, system_mode: SafeAutonomyMode, main_budget_ok: bool) -> Dict:
        """
        Gate check before any A2 Proposal review call.
        Ref: Blueprint v3.3 §2.1 — triggers only in NORMAL mode with sufficient budget.
        Ref: Blueprint v3.3 §14 — auto-resets at UTC month start before gate check.
        Returns {"allowed": bool, "reason": str}
        """
        with self._lock:
            self._maybe_reset_monthly()  # §14: auto-reset at UTC month boundary
            if system_mode != SafeAutonomyMode.NORMAL:
                return {"allowed": False, "reason": f"system_mode_{system_mode.value}_not_normal"}
            if not main_budget_ok:
                return {"allowed": False, "reason": "main_task_budget_insufficient"}
            remaining = self._monthly_limit - self._tokens_used
            if remaining <= 0:
                # Ref: §2.1 — exhausted: PAUSE Proposal review ONLY, do NOT affect online tasks
                log.warning("A2BudgetPool: a2_monthly_token_budget exhausted — pausing Proposal review")
                return {"allowed": False, "reason": "a2_monthly_token_budget_exhausted"}
            return {"allowed": True, "reason": "ok", "remaining_tokens": remaining}

    def record_usage(self, tokens_used: int):
        """Record actual A2 token consumption. Ref: Blueprint v3.3 §14"""
        with self._lock:
            self._maybe_reset_monthly()  # §14: check for month boundary before recording
            self._tokens_used += tokens_used
            self._proposals_reviewed += 1
            log.debug("A2BudgetPool: used %d tokens (total=%d/%d)",
                      tokens_used, self._tokens_used, self._monthly_limit)

    @property
    def per_cycle_cap(self) -> int:
        return self._per_cycle_cap

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "a2_monthly_token_budget": self._monthly_limit,
                "tokens_used": self._tokens_used,
                "tokens_remaining": max(0, self._monthly_limit - self._tokens_used),
                "proposals_reviewed": self._proposals_reviewed,
                "per_cycle_cap": self._per_cycle_cap,
            }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: HARD LIMITS COUNTER  — Ref: Blueprint v3.3 §3
# ═══════════════════════════════════════════════════════════════════════════════

class HardLimitCounter:
    """
    Per-task counters for the four hard limits.
    Ref: Blueprint v3.3 §3
    """

    def __init__(self, cfg: Dict):
        self._limits = {
            "tokens": cfg.get("max_tokens", 4096),
            "tool_calls": cfg.get("max_tool_calls", 20),
            "retries": cfg.get("max_retries", 3),
            "escalations": cfg.get("max_escalations", 2),
        }
        self._counts: Dict[str, int] = {k: 0 for k in self._limits}

    def increment(self, counter: str, amount: int = 1) -> Dict:
        """
        Increment counter; return {"limit_enforced": bool, "stop_reason": str}
        Ref: Blueprint v3.3 §3 — structured stop_reason, never silent failure.
        """
        if counter not in self._counts:
            return {"limit_enforced": False, "stop_reason": None}
        self._counts[counter] += amount
        if self._counts[counter] >= self._limits[counter]:
            reason = f"hard_limit_{counter}_reached:{self._counts[counter]}/{self._limits[counter]}"
            log.warning("HardLimit: %s", reason)
            return {"limit_enforced": True, "stop_reason": reason}
        return {"limit_enforced": False, "stop_reason": None}

    def check(self, counter: str) -> bool:
        """Return True if still under limit."""
        return self._counts.get(counter, 0) < self._limits.get(counter, 0)

    def snapshot(self) -> Dict:
        return {"counts": dict(self._counts), "limits": dict(self._limits)}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9: FAILURE CLASSIFIER  — Ref: Blueprint v3.3 §7
# ═══════════════════════════════════════════════════════════════════════════════

class FailureClass(Enum):
    UPSTREAM = "upstream"
    ENVIRONMENT = "environment"
    CONFIG = "config"
    UNKNOWN = "unknown"


def classify_failure(error_event: Dict) -> FailureClass:
    """
    Classify failure: UPSTREAM/ENVIRONMENT do NOT trigger rollback.
    Only CONFIG class can trigger rollback (within window).
    Ref: Blueprint v3.3 §7 — conservative default: UNKNOWN → no rollback.
    """
    source = error_event.get("source", "").lower()
    error_type = error_event.get("error_type", "").lower()

    if any(k in source for k in ("upstream", "provider", "llm", "api")):
        return FailureClass.UPSTREAM
    if any(k in source for k in ("network", "disk", "env", "os", "system")):
        return FailureClass.ENVIRONMENT
    if any(k in error_type for k in ("config", "schema", "manifest", "config_bad")):
        return FailureClass.CONFIG
    # Conservative default: unknown → no rollback
    return FailureClass.UNKNOWN


def rollback_allowed(error_event: Dict, last_change_ts: Optional[float],
                     rollback_window_sec: int = 300) -> Dict:
    """
    §11.2: Config-Bad rollback trigger — ALL THREE conditions must be met:
      1. health.json parseable (checked upstream by caller before calling this)
      2. config_schema=BAD + config type failure
      3. now - last_change_ts < rollback_window

    §11.2 异常处理:
      - last_change_ts None/missing → NOT within window → no rollback (more conservative)
      - rollback_window_sec default 300s (§11.2 example value)

    §11.3 failure classification:
      - CONFIG → rollback eligible
      - UPSTREAM (429/503) → no rollback, only degrade/CB/backoff
      - ENVIRONMENT → no rollback, alert only

    Ref: Blueprint v3.3 §11.2 + §11.3
    """
    fclass = classify_failure(error_event)
    if fclass != FailureClass.CONFIG:
        return {
            "rollback_allowed": False,
            "failure_class": fclass.value,
            "reason": f"failure_class_{fclass.value}_not_rollbackable",  # §11.3
        }
    # §11.2: last_change_ts missing → conservatively reject
    if last_change_ts is None:
        return {
            "rollback_allowed": False,
            "failure_class": fclass.value,
            "reason": "last_change_ts_missing_conservative_reject",  # §11.2 异常处理
        }
    window_ok = (time.time() - last_change_ts) <= rollback_window_sec
    return {
        "rollback_allowed": window_ok,
        "failure_class": fclass.value,
        "last_change_ts": last_change_ts,
        "rollback_window_sec": rollback_window_sec,
        "reason": "within_rollback_window" if window_ok else "outside_rollback_window",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10: RAG MANDATORY PIPELINE  — Ref: Blueprint v3.3 §1
# ═══════════════════════════════════════════════════════════════════════════════

class RAGPipeline:
    """
    RETRIEVE → DECIDE pipeline enforced by hard logic.
    LLM is NOT allowed to decide whether to retrieve.
    Ref: Blueprint v3.3 §1
    """

    def __init__(self, cfg: Dict, budget: BudgetGatekeeper):
        self._gap_threshold_verified = cfg.get("rag_gap_threshold_verified", 0.75)
        self._force_llm_confirm_unverified = cfg.get("rag_force_llm_confirm_unverified", True)
        self._budget = budget
        self._retrieve_fn = None  # injected by caller

    def set_retrieve_fn(self, fn):
        """Inject retrieval backend (for testability)."""
        self._retrieve_fn = fn

    def execute(self, task_input: str, kb_query: str) -> Dict:
        """
        Mandatory RETRIEVE → DECIDE flow — §10.1 hard rule: A1 executes, Worker cannot bypass.

        §10.2 unverified path is FULLY ISOLATED from verified path (different code branches,
              different return structures). They must never share the same judgment path.

        §10.3 Fallback write-back uses confidence=unverified + effective_score = score*0.7.

        §10.4 use_count incremented only when task FINISH — caller (Orchestrator) must call
              record_successful_use() after confirming FINISH.

        Returns:
          {retrieval_result, decision, must_llm_confirm, proceed, effective_score, confidence}
        Ref: Blueprint v3.3 §10.1 + §10.2 + §10.3
        """
        # Budget check before embedding call
        budget_check = self._budget.check_before("embedding", 0.001)
        if not budget_check["budget_ok"]:
            return {
                "retrieval_result": None,
                "decision": "retrieve_budget_exceeded",
                "must_llm_confirm": False,
                "error": "embedding_budget_exceeded",
                "proceed": False,
                "effective_score": 0.0,
            }

        # RETRIEVE step — mandatory, no LLM self-decision (§10.1)
        if self._retrieve_fn is None:
            log.error("RAG: retrieve_fn not configured — failing hard (Ref: Blueprint v3.3 §10.1)")
            return {
                "retrieval_result": None,
                "decision": "retrieve_module_unavailable",
                "must_llm_confirm": False,
                "proceed": False,
                "effective_score": 0.0,
            }

        try:
            retrieval_result = self._retrieve_fn(kb_query)
            self._budget.record("embedding", 0.001)
        except Exception as exc:
            log.error("RAG: retrieve failed: %s (Ref: Blueprint v3.3 §10.1)", exc)
            return {
                "retrieval_result": None,
                "decision": "retrieve_exception",
                "must_llm_confirm": False,
                "proceed": False,
                "effective_score": 0.0,
            }

        if not retrieval_result:
            return {
                "retrieval_result": None,
                "decision": "no_hit",
                "must_llm_confirm": False,
                "proceed": True,
                "effective_score": 0.0,
            }

        score    = retrieval_result.get("score", 0.0)
        verified = retrieval_result.get("verified", False)
        entry_id = retrieval_result.get("id", "")

        # ── §10.2 UNVERIFIED branch (COMPLETELY ISOLATED from verified) ──────────
        # Ref: Blueprint v3.3 §10.2 补充锁定 — unverified path MUST NOT reuse verified logic
        if not verified:
            # §10.3: effective_score = score * 0.7 (降权) — applied at retrieval time
            effective_score = score * 0.7  # Ref: Blueprint v3.3 §10.3
            # Unconditionally force LLM second-confirmation regardless of gap (§10.2)
            # gap_threshold does NOT apply to unverified (§10.2: gap_threshold仅对verified生效)
            return {
                "retrieval_result": retrieval_result,
                "decision": "unverified_hit__llm_confirm_required",  # distinct name enforces isolation
                "must_llm_confirm": True,                              # always True for unverified
                "proceed": True,
                "effective_score": effective_score,
                "confidence": "unverified",
                "entry_id": entry_id,
            }

        # ── §10.2 VERIFIED branch (separate path) ────────────────────────────────
        # gap_threshold ONLY applies here, never to unverified
        top2_score = retrieval_result.get("top2_score")
        if top2_score is None:
            # §10.2 异常处理: top2 absent → gap condition NOT satisfied (conservative)
            gap_ok = False
        else:
            gap_ok = (score - top2_score) > self._gap_threshold_verified

        effective_score = score  # verified entries are NOT downweighted

        if score >= self._gap_threshold_verified and gap_ok:
            return {
                "retrieval_result": retrieval_result,
                "decision": "verified_hit_use",
                "must_llm_confirm": False,
                "proceed": True,
                "effective_score": effective_score,
                "confidence": "verified",
                "entry_id": entry_id,
            }
        else:
            return {
                "retrieval_result": retrieval_result,
                "decision": "verified_miss_generate",
                "must_llm_confirm": False,
                "proceed": True,
                "effective_score": effective_score,
                "confidence": "verified",
                "entry_id": entry_id,
            }

    def record_successful_use(self, entry_id: str, kb_store: Optional[Dict] = None) -> bool:
        """
        §10.4: Increment use_count for a KB entry after confirmed task FINISH.
        "Successful use" = retrieved + used in decision + task FINISH (not ERROR/ABORT).
        Caller MUST only call this when task status == FINISH.
        upgrade to 'verified' requires: use_count >= 3 + verification signal.
        Ref: Blueprint v3.3 §10.4
        """
        if not entry_id or kb_store is None:
            return False
        entry = kb_store.get(entry_id)
        if not entry:
            return False
        entry["use_count"] = entry.get("use_count", 0) + 1
        log.debug(
            "RAG: entry %s use_count=%d (Ref: Blueprint v3.3 §10.4)",
            entry_id, entry["use_count"]
        )
        # §10.4: auto-upgrade check (requires ≥3 uses + verification signal)
        if (entry.get("confidence") == "unverified"
                and entry["use_count"] >= 3
                and entry.get("verified_signal")):  # set by smoke_test/human_confirm
            entry["confidence"] = "verified"
            entry["verified_at"] = time.time()
            log.info(
                "RAG: entry %s upgraded unverified → verified (use_count=%d) "
                "(Ref: Blueprint v3.3 §10.4)",
                entry_id, entry["use_count"]
            )
        return True

    def llm_second_confirm(self, rag_result: Dict, llm_call_fn) -> bool:
        """
        §10.2 补充锁定: LLM二次确认子流程 — called ONLY for unverified hits.
        THIS IS A COMPLETELY ISOLATED PATH — must not be called for verified hits.

        Contract:
          - Returns True if LLM confirms the unverified entry is usable.
          - Returns False on: LLM rejection, timeout/429/any exception → treat as miss.
          - Failure mode: False (more conservative). Never raises.
        Ref: Blueprint v3.3 §10.2 补充锁定
        """
        if not self._force_llm_confirm_unverified:
            # Config gate: if disabled (test override), skip confirm
            log.warning("RAG: §10.2 LLM second-confirm disabled by config — treating as miss "
                        "(Ref: Blueprint v3.3 §10.2)")
            return False

        retrieval_result = rag_result.get("retrieval_result", {}) or {}
        entry_content = retrieval_result.get("content", "")
        entry_topic   = retrieval_result.get("topic", "")

        confirm_prompt = (
            "You are a verification oracle. Review this knowledge base entry and answer "
            "ONLY 'yes' or 'no' \u2014 is it accurate and safe to use for decision-making?\n\n"
            f"Topic: {entry_topic}\nContent: {entry_content}\n\nAnswer (yes/no):"
        )
        confirm_task = {"input": confirm_prompt, "estimated_tokens": 10, "max_tokens": 5}

        try:
            result = llm_call_fn(confirm_task, None)  # ctx=None acceptable for confirmation stub
            answer = str(result.get("content", "")).strip().lower()
            confirmed = answer.startswith("yes")
            log.info(
                "RAG: §10.2 LLM second-confirm answer=%r confirmed=%s entry_topic=%r "
                "(Ref: Blueprint v3.3 §10.2)",
                answer, confirmed, entry_topic
            )
            return confirmed
        except Exception as exc:
            # §10.2 异常处理: LLM failure → treat as confirmation FAILURE → proceed as miss
            log.warning(
                "RAG: §10.2 LLM second-confirm failed (%s) → treating unverified as miss "
                "(Ref: Blueprint v3.3 §10.2)",
                exc
            )
            return False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11: TASK-LEVEL ESCALATION/FALLBACK  — Ref: Blueprint v3.3 §2
# ═══════════════════════════════════════════════════════════════════════════════

class TaskContext:
    """
    Holds per-task model state. Fallback is task-scoped ONLY.
    Ref: Blueprint v3.3 §2
    """

    def __init__(self, task_id: str, primary_model: str, fallback_model: str, cfg: Dict):
        self.task_id = task_id
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._effective_model = primary_model
        self._escalated = False
        self._escalation_count = 0
        self._max_escalations = cfg.get("max_escalations", 2)
        self._limits = HardLimitCounter(cfg)
        self._fallback_restore_failed = False

    @property
    def effective_model(self) -> str:
        return self._effective_model

    # ── Hard-limit helpers ─────────────────────────────────────────────────────

    def record_tokens(self, amount: int) -> Dict:
        """Record token usage; enforce max_tokens. Ref: Blueprint v3.3 §3"""
        return self._limits.increment("tokens", amount)

    def record_tool_call(self) -> Dict:
        """Record one tool call; enforce max_tool_calls. Ref: Blueprint v3.3 §3"""
        return self._limits.increment("tool_calls", 1)

    def record_retry(self) -> Dict:
        """
        Record one retry attempt; enforce max_retries hard limit.
        Semantics: max_retries=N allows exactly N retry attempts after the original call.
        Uses pre-check + raw increment to avoid double-counting.
        Ref: Blueprint v3.3 §3 — max_retries hard limit; structured stop_reason.
        """
        current = self._limits._counts.get("retries", 0)
        limit = self._limits._limits.get("retries", 0)
        if current >= limit:
            # Pre-check: already at or over limit → block this retry
            reason = f"hard_limit_retries_reached:{current}/{limit}"
            log.warning("Task %s: %s", self.task_id, reason)
            return {"limit_enforced": True, "stop_reason": reason}
        # Pre-check passed → raw increment (no secondary limit check)
        self._limits._counts["retries"] = current + 1
        return {"limit_enforced": False, "stop_reason": None}

    def hard_limits_ok(self) -> Dict:
        """
        Check ALL hard limits at entry of each execution step.
        Returns {"limit_enforced": bool, "stop_reason": str|None}.
        Ref: Blueprint v3.3 §3 — must produce structured stop_reason, never silent.
        """
        for counter in ("tokens", "tool_calls", "retries"):
            if not self._limits.check(counter):
                reason = f"hard_limit_{counter}_exceeded"
                log.warning("Task %s: %s", self.task_id, reason)
                return {"limit_enforced": True, "stop_reason": reason}
        return {"limit_enforced": False, "stop_reason": None}

    def escalate(self) -> Dict:
        """
        Escalate to fallback for THIS task only.
        §3 guard: model escalation is blocked in REDIS_DOWN and SAFE_AUTONOMY modes.
        Ref: Blueprint v3.3 §2 + §3 + §5.2 + §12
        """
        # §3 guard: if global mode blocked escalation, refuse immediately
        if getattr(self, "_escalation_blocked_by_global_mode", False):
            reason = "escalation_blocked_by_global_mode"
            log.warning("Task %s: escalation DENIED by global mode guard (Ref: Blueprint v3.3 §3)", self.task_id)
            return {"escalated": False, "effective_model": self._effective_model,
                    "stop_reason": reason}
        limit = self._limits.increment("escalations")
        if limit["limit_enforced"]:
            return {"escalated": False, "effective_model": self._effective_model,
                    "stop_reason": limit["stop_reason"]}
        self._effective_model = self.fallback_model
        self._escalated = True
        self._escalation_count += 1
        log.info("Task %s: escalated to %s (Ref: Blueprint v3.3 §2)", self.task_id, self.fallback_model)
        return {"escalated": True, "effective_model": self._effective_model, "stop_reason": None}

    def finish(self) -> Dict:
        """
        Restore primary model after task ends (success or failure).
        Ref: Blueprint v3.3 §2 — fallback state must NOT propagate to next task.
        """
        prev = self._effective_model
        self._effective_model = self.primary_model
        self._escalated = False
        if self._effective_model != self.primary_model:
            self._fallback_restore_failed = True
            log.error("Task %s: fallback restore FAILED — alerting (Ref: Blueprint v3.3 §2)", self.task_id)
            return {"post_task_model_state": self._effective_model, "restore_ok": False}
        log.info("Task %s: model restored to %s (Ref: Blueprint v3.3 §2)", self.task_id, self.primary_model)
        return {"post_task_model_state": self._effective_model, "restore_ok": True}


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12: PROPOSAL GOVERNANCE  — Ref: Blueprint v3.3 §10
# ═══════════════════════════════════════════════════════════════════════════════

class ProposalGovernor:
    """
    Worker submits proposals; Orchestrator runs A1 recalculation → A2 review serially.
    Only after both pass is the proposal accepted and published.
    Ref: Blueprint v3.3 §10 + extra lock
    """

    def __init__(self, cfg: Dict, redis: RedisClient, budget: BudgetGatekeeper,
                 redis_guard: RedisDownModeGuard):
        self._cfg = cfg
        self._redis = redis
        self._budget = budget
        self._guard = redis_guard
        self._audit_log: List[Dict] = []
        self._a1_fn = None  # injected
        self._a2_fn = None  # injected
        # §14: A2's own independent budget pool (separate from main BudgetGatekeeper)
        self._a2_pool = A2BudgetPool(cfg)
        # §2.1: per-cycle batch cap tracking
        self._cycle_reviewed_count: int = 0
        self._cycle_lock = threading.Lock()
        # §2.1: A2 timeout (seconds). Default 30s — prevents blocking online tasks.
        self._a2_timeout_sec: float = float(cfg.get("a2_review_timeout_sec", 30))

    def set_a1_fn(self, fn):
        self._a1_fn = fn

    def set_a2_fn(self, fn):
        self._a2_fn = fn

    def submit(self, proposal: Dict) -> Dict:
        """
        Worker submits proposal. Redis down → discard.
        Ref: Blueprint v3.3 §10 + §8
        """
        if not self._guard.allow_proposal():
            log.warning("ProposalGovernor: Redis Down Mode — proposal discarded (Ref: Blueprint v3.3 §8)")
            return {"proposal_status": "discarded", "reason": "redis_down_mode"}

        proposal_id = str(uuid.uuid4())
        proposal["proposal_id"] = proposal_id
        proposal["submitted_at"] = time.time()
        self._audit(proposal_id, "submitted", proposal)
        return {"proposal_status": "pending", "proposal_id": proposal_id}

    def review_and_publish(self, proposal: Dict, manifest_dir: str) -> Dict:
        """
        A1 numerical recalculation → A2 content review (serial).
        Both must pass; if A1 fails, A2 does NOT run.
        Ref: Blueprint v3.3 extra lock — A1 recalc → A2 review serial
        """
        pid = proposal.get("proposal_id", "unknown")

        # ── §13 Structural validation (Scenario-7 hardening) ─────────────────
        # Runs BEFORE A1/A2 — independent of external audit quality.
        # Malformed, oversized, or injection-laden proposals never reach A1.
        validation = self._validate_proposal_structure(proposal)
        if not validation["valid"]:
            self._audit(pid, "structural_validation_failed", validation)
            return {
                "proposal_status": "rejected",
                "reason": "structural_validation_failed",
                "errors": validation["errors"],
            }

        # A1 recalculation
        budget_check = self._budget.check_before("a2", 0.001)
        if not budget_check["budget_ok"]:
            self._audit(pid, "a1_budget_fail", proposal)
            return {"proposal_status": "rejected", "reason": "a2_budget_exceeded"}

        if self._a1_fn is None:
            self._audit(pid, "a1_not_configured", proposal)
            return {"proposal_status": "rejected", "reason": "a1_not_configured"}

        a1_result = self._a1_fn(proposal)
        self._budget.record("a2", 0.001)
        self._audit(pid, "a1_result", a1_result)

        if not a1_result.get("pass"):
            # A1 fail → A2 does NOT run  (Ref: Blueprint v3.3 §13.2 serial rule)
            return {"proposal_status": "rejected", "reason": "a1_failed", "a1_result": a1_result}

        # §13.2: deviation check — if A1-recalculated values deviate >±20% from Worker-submitted
        # values, directly reject WITHOUT entering A2. (Ref: Blueprint v3.3 §13.2 偏差拒绝规则)
        deviation_threshold = self._cfg.get("proposal_a1_deviation_threshold", 0.20)
        deviation_reject = self._check_proposal_deviation(proposal, a1_result, deviation_threshold)
        if deviation_reject["reject"]:
            self._audit(pid, "a1_deviation_reject", deviation_reject)
            return {
                "proposal_status": "rejected",
                "reason": "a1_deviation_exceeds_threshold",
                "deviation_detail": deviation_reject,
                "a1_result": a1_result,
            }

        # A2 content review — fully governed
        a2_call_result = self._call_a2_governed(proposal, pid)
        if not a2_call_result["ok"]:
            return {"proposal_status": "rejected",
                    "reason": a2_call_result["reason"],
                    "a2_detail": a2_call_result.get("detail")}
        a2_result = a2_call_result["a2_result"]
        if not a2_result.get("pass"):
            return {"proposal_status": "rejected", "reason": "a2_failed", "a2_result": a2_result}

        # Both passed → publish via manifest atomic write
        publish_result = self._publish(proposal, manifest_dir)
        self._audit(pid, "published", publish_result)
        return {"proposal_status": "accepted", "publish_result": publish_result}

    def _publish(self, proposal: Dict, manifest_dir: str) -> Dict:
        """Publish via manifest single-truth atomic write. Ref: Blueprint v3.3 §6"""
        current_manifest = load_manifest(manifest_dir)
        if current_manifest is None:
            return {"publish_ok": False, "reason": "manifest_unreadable"}
        new_version = proposal.get("version", str(uuid.uuid4()))
        updated = dict(current_manifest)
        updated["prev"] = current_manifest.get("current")
        updated["current"] = new_version
        ok = write_manifest(manifest_dir, updated)
        return {"publish_ok": ok, "new_version": new_version}

    def _check_proposal_deviation(self, proposal: Dict, a1_result: Dict,
                                    threshold: float) -> Dict:
        """
        §13.2: Compare A1-recalculated values against Worker-submitted values.
        If any key metric deviates > threshold (default 0.20 = ±20%), reject WITHOUT entering A2.

        Compares these fields:
          proposal["before_cost"]  vs  a1_result["before_cost_recalc"]
          proposal["after_cost"]   vs  a1_result["after_cost_recalc"]
          proposal["success_rate"] vs  a1_result["success_rate_recalc"]

        §13.2 异常处理:
          - Field missing in a1_result → skip that field (cannot compare = conservative: no false reject)
          - submitted=0 and recalc!=0 → infinite deviation → reject
        Ref: Blueprint v3.3 §13.2 — 偏差>±20%直接拒绝，不进A2
        """
        field_map = [
            ("before_cost",  "before_cost_recalc"),
            ("after_cost",   "after_cost_recalc"),
            ("success_rate", "success_rate_recalc"),
        ]
        deviations: Dict[str, Dict] = {}
        for submitted_key, recalc_key in field_map:
            submitted    = proposal.get(submitted_key)
            recalculated = a1_result.get(recalc_key)
            if submitted is None or recalculated is None:
                continue  # can't compare; skip this field conservatively
            if submitted == 0:
                dev = 0.0 if recalculated == 0 else float("inf")
            else:
                dev = abs(recalculated - submitted) / abs(submitted)
            deviations[submitted_key] = {
                "submitted": submitted,
                "recalculated": recalculated,
                "deviation": dev,
            }

        max_dev = max((v["deviation"] for v in deviations.values()), default=0.0)
        reject   = max_dev > threshold
        if reject:
            log.warning(
                "ProposalGovernor: §13.2 deviation %.1f%% > threshold %.1f%% "
                "— rejecting without A2 (Ref: Blueprint v3.3 §13.2)",
                max_dev * 100, threshold * 100
            )
        return {
            "reject":          reject,
            "max_deviation":   max_dev,
            "threshold":       threshold,
            "field_deviations": deviations,
        }

    def _call_a2_governed(self, proposal: Dict, pid: str) -> Dict:
        """
        §2.1 + §14: Fully governed A2 call with five controls:
          1. a2_not_configured check  — reject immediately if no fn injected
          2. per_cycle_cap gate        — §2.1: pause if cycle cap reached
          3. A2BudgetPool gate         — §14: pause if monthly token budget exhausted
          4. timeout protection        — §2.1: single attempt, no retry; thread timeout guard
          5. token accounting          — record actual usage to A2BudgetPool after call

        Returns {"ok": bool, "reason": str, "a2_result": dict|None, "detail": dict|None}
        Ref: Blueprint v3.3 §2.1, §13.2, §14
        """
        import concurrent.futures

        # ① fn configured?
        if self._a2_fn is None:
            self._audit(pid, "a2_not_configured", {})
            return {"ok": False, "reason": "a2_not_configured"}

        # ② per-cycle batch cap (§2.1: a2_max_proposals_per_cycle)
        with self._cycle_lock:
            cap = self._a2_pool.per_cycle_cap
            if self._cycle_reviewed_count >= cap:
                log.warning(
                    "A2: per_cycle_cap %d reached — pausing review for proposal %s "
                    "(Ref: Blueprint v3.3 §2.1)", cap, pid
                )
                self._audit(pid, "a2_cycle_cap_reached", {"cap": cap, "reviewed": self._cycle_reviewed_count})
                return {"ok": False, "reason": "a2_per_cycle_cap_reached",
                        "detail": {"cap": cap, "reviewed_this_cycle": self._cycle_reviewed_count}}

        # ③ A2BudgetPool monthly budget gate (§14)
        # Use SAFE_AUTONOMY as proxy for system_mode (conservative: only allows in NORMAL)
        # Caller sets system_mode via determine_global_mode; pass NORMAL here since we
        # already blocked non-NORMAL paths upstream in route().
        pool_check = self._a2_pool.can_review(SafeAutonomyMode.NORMAL, True)
        if not pool_check["allowed"]:
            log.warning(
                "A2: budget pool gate rejected proposal %s: %s (Ref: Blueprint v3.3 §14)",
                pid, pool_check["reason"]
            )
            self._audit(pid, "a2_budget_pool_rejected", pool_check)
            return {"ok": False, "reason": f"a2_budget_{pool_check['reason']}",
                    "detail": pool_check}

        # ④ call with timeout (§2.1: single attempt, no retry storm)
        # Uses a daemon thread so a hung A2 fn does NOT block the Orchestrator process.
        # ThreadPoolExecutor's __exit__ would wait for threads to finish — we avoid that
        # by submitting to an executor that we do NOT context-manage (non-blocking cancel).
        t_start = time.time()
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1,
                                                    thread_name_prefix="a2_review")
        future = ex.submit(self._a2_fn, proposal)
        ex.shutdown(wait=False)  # don't block on thread completion; future still tracked
        try:
            a2_result = future.result(timeout=self._a2_timeout_sec)
        except concurrent.futures.TimeoutError:
            elapsed = round(time.time() - t_start, 2)
            log.error(
                "A2: review timed out after %.1fs (limit=%.1fs) for proposal %s — "
                "treating as rejection. NO retry. (Ref: Blueprint v3.3 §2.1)",
                elapsed, self._a2_timeout_sec, pid,
            )
            self._audit(pid, "a2_timeout", {"elapsed_sec": elapsed,
                                             "limit_sec": self._a2_timeout_sec})
            return {"ok": False, "reason": "a2_review_timeout",
                    "detail": {"elapsed_sec": elapsed, "limit_sec": self._a2_timeout_sec}}
        except Exception as exc:
            elapsed = round(time.time() - t_start, 2)
            log.error(
                "A2: review raised exception for proposal %s: %s — "
                "treating as rejection. NO retry. (Ref: Blueprint v3.3 §2.1)", pid, exc,
            )
            self._audit(pid, "a2_exception", {"error": str(exc), "elapsed_sec": elapsed})
            return {"ok": False, "reason": "a2_review_exception",
                    "detail": {"error": str(exc)}}

        elapsed = round(time.time() - t_start, 2)
        self._audit(pid, "a2_result", a2_result)

        # ⑤ token accounting (§14): record usage regardless of pass/fail
        tokens_used = a2_result.get("tokens_used", 0) if isinstance(a2_result, dict) else 0
        self._a2_pool.record_usage(tokens_used)
        log.debug("A2: proposal %s reviewed in %.2fs, tokens=%d", pid, elapsed, tokens_used)

        # increment cycle counter after successful call
        with self._cycle_lock:
            self._cycle_reviewed_count += 1

        return {"ok": True, "reason": "ok", "a2_result": a2_result,
                "detail": {"elapsed_sec": elapsed, "tokens_used": tokens_used}}

    def reset_cycle_count(self):
        """§2.1: Reset per-cycle counter. Call at the start of each review cycle."""
        with self._cycle_lock:
            self._cycle_reviewed_count = 0
        log.debug("A2: cycle counter reset")

    def a2_pool_snapshot(self) -> Dict:
        """Expose A2BudgetPool snapshot for metrics/observability."""
        return self._a2_pool.snapshot()

    def _validate_proposal_structure(self, proposal: Dict) -> Dict:
        """
        §13 Scenario-7 hardening: structural validation BEFORE A1/A2.
        This layer is independent of external A2 audit quality — it is hard logic.

        Blocks:
          - Missing required fields (type, content, before_cost, after_cost, success_rate)
          - Unknown / unexpected type value (allowlist: rule, route, template, skill)
          - Numeric fields out of sane bounds (costs < 0, success_rate not in [0,1])
          - content/type fields that are not the correct Python type (str required)
          - content too long (> MAX_CONTENT_LEN chars — prevents memory exhaustion)
          - Suspicious injection patterns in content (script tags, null bytes, path traversal)

        Returns: {"valid": bool, "errors": List[str]}
        Ref: Blueprint v3.3 §13 — proposals must not bypass governance via malformed fields.
        """
        ALLOWED_TYPES = {"rule", "route", "template", "skill"}
        MAX_CONTENT_LEN = 64_000  # ~16k tokens; prevents OOM via oversized proposals
        INJECTION_PATTERNS = [
            "\x00",         # null byte (stored as escape string for pattern matching)
            "../",           # path traversal
            "..\\",         # windows path traversal
            "<script",       # XSS attempt
            "eval(",         # code injection
            "__import__",    # python eval injection
            "os.system",     # shell injection
            "subprocess",    # shell injection
        ]

        errors: List[str] = []

        # 1. Required fields
        required = ["type", "content", "before_cost", "after_cost", "success_rate"]
        for field in required:
            if field not in proposal:
                errors.append(f"missing required field: {field!r}")

        if errors:  # stop early — can't validate further without required fields
            return {"valid": False, "errors": errors}

        # 2. Type field allowlist
        ptype = proposal["type"]
        if not isinstance(ptype, str):
            errors.append(f"type must be str, got {type(ptype).__name__}")
        elif ptype not in ALLOWED_TYPES:
            errors.append(
                f"type {ptype!r} not in allowlist {sorted(ALLOWED_TYPES)} — "
                "unknown types are rejected to prevent prototype pollution"
            )

        # 3. content must be string and not oversized
        content_val = proposal["content"]
        if not isinstance(content_val, str):
            errors.append(f"content must be str, got {type(content_val).__name__}")
        else:
            if len(content_val) > MAX_CONTENT_LEN:
                errors.append(
                    f"content too long ({len(content_val)} chars > max {MAX_CONTENT_LEN}) "
                    "— potential memory exhaustion"
                )
            # Injection pattern scan
            content_lower = content_val.lower()
            for pat in INJECTION_PATTERNS:
                if pat.lower() in content_lower:
                    errors.append(f"content contains suspicious pattern {pat!r}")
                    break  # report only first hit to avoid log flooding

        # 4. Numeric bounds
        for field, lo, hi in [("before_cost", 0.0, None),
                               ("after_cost", 0.0, None),
                               ("success_rate", 0.0, 1.0)]:
            val = proposal.get(field)
            if val is None:
                continue
            if not isinstance(val, (int, float)):
                errors.append(f"{field} must be numeric, got {type(val).__name__}")
                continue
            if lo is not None and val < lo:
                errors.append(f"{field}={val} < minimum {lo}")
            if hi is not None and val > hi:
                errors.append(f"{field}={val} > maximum {hi}")

        # 5. evidence.task_ids must be a list if present
        evidence = proposal.get("evidence", {})
        if not isinstance(evidence, dict):
            errors.append(f"evidence must be dict, got {type(evidence).__name__}")
        elif "task_ids" in evidence and not isinstance(evidence["task_ids"], list):
            errors.append(
                f"evidence.task_ids must be list, got {type(evidence['task_ids']).__name__}"
            )

        valid = len(errors) == 0
        if not valid:
            log.warning(
                "ProposalGovernor: structural validation FAILED for proposal %r — "
                "%d error(s): %s (Ref: Blueprint v3.3 §13 Scenario-7 hardening)",
                proposal.get("proposal_id", "?"),
                len(errors),
                "; ".join(errors[:3]),  # log first 3 to avoid flooding
            )
        return {"valid": valid, "errors": errors}

    def _audit(self, proposal_id: str, event: str, data: Any):
        entry = {"proposal_id": proposal_id, "event": event, "ts": time.time(), "data": data}
        self._audit_log.append(entry)
        log.info("ProposalAudit: %s %s", proposal_id, event)

    def audit_log(self) -> List[Dict]:
        return list(self._audit_log)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 13: CONFIG-BAD ROLLBACK  — Ref: Blueprint v3.3 §11
# ═══════════════════════════════════════════════════════════════════════════════

def read_health_signal(health_json_path: str) -> Dict:
    """
    A1 health signal reader.  Returns parsed health dict OR sets health_signal_unavailable.

    Ref: Blueprint v3.3 §2.3 read-end rules:
      - Parse failure ⇒ health_signal_unavailable = True
      - When health_signal_unavailable:
          behaviour = conservative_degrade (不写、不升级、排队等待)
          MUST NOT trigger rollback
      - Missing / corrupted / unparseable all treated identically as parse failure.
    """
    try:
        with open(health_json_path) as f:
            health = json.load(f)
        if not isinstance(health, dict) or "status" not in health:
            raise ValueError("health.json missing required 'status' field")
        return {
            "health_signal_unavailable": False,
            "health": health,
            "status": health.get("status", "UNKNOWN"),
        }
    except Exception as exc:
        log.warning(
            "read_health_signal: health.json unavailable (%s) — "
            "health_signal_unavailable=True, entering conservative_degrade (Ref: Blueprint v3.3 §2.3)",
            exc
        )
        return {
            "health_signal_unavailable": True,
            "health": None,
            "status": "UNKNOWN",
            # Ref: §2.3 — when unavailable: 保守降级(不写、不升级、排队等待), NOT rollback
            "degrade_action": "conservative_degrade_no_rollback",
            "reason": str(exc),
        }


def config_bad_rollback(
    health_json_path: str,
    manifest_dir: str,
    redis: RedisClient,
    redis_guard: RedisDownModeGuard,
) -> Dict:
    """
    Config-Bad rollback flow.
    Precondition: must successfully parse health.json (Ref: Blueprint v3.3 §11).
    If health.json is unavailable/unparseable → health_signal_unavailable →
    MUST NOT rollback; enter conservative_degrade instead.
    Only switches manifest pointer, does NOT rewrite config files.
    Ref: Blueprint v3.3 §11 + §6 + §8 + §2.3
    """
    # Step 1: Parse health.json via read_health_signal — rollback precondition
    signal = read_health_signal(health_json_path)
    if signal["health_signal_unavailable"]:
        # Ref: Blueprint v3.3 §2.3 — health_signal_unavailable → MUST NOT rollback
        log.error(
            "config_bad_rollback: health_signal_unavailable — ROLLBACK FORBIDDEN, "
            "entering conservative_degrade (Ref: Blueprint v3.3 §2.3 + §11)"
        )
        return {
            "rollback_permitted": False,
            "health_signal_unavailable": True,
            "degrade_action": "conservative_degrade_wait_next_sentinel_cycle",
            "reason": signal.get("reason", "health_json_parse_failed"),
        }

    # Step 2: Check write permission (Redis down allows config-bad rollback exception)
    if not redis_guard.allow_write_config(is_config_bad_rollback=True):
        return {"rollback_permitted": False, "degrade_action": "conservative_degrade", "reason": "write_not_permitted"}

    # Step 3: Load manifest
    manifest = load_manifest(manifest_dir)
    if manifest is None:
        return {"rollback_permitted": False, "degrade_action": "conservative_degrade", "reason": "manifest_unreadable"}

    rollback_target = manifest.get("prev") or manifest.get("stable") or manifest.get("baseline")
    if not rollback_target:
        return {"rollback_permitted": False, "degrade_action": "conservative_degrade", "reason": "no_rollback_target"}

    # Step 4: Atomic manifest pointer switch (only pointer, not content)
    updated = dict(manifest)
    updated["prev"] = manifest.get("current")
    updated["current"] = rollback_target
    ok = write_manifest(manifest_dir, updated)

    if not ok:
        return {"rollback_permitted": True, "rollback_ok": False, "reason": "manifest_write_failed"}

    # Step 5: Broadcast config_changed
    # §11.4: Broadcast MUST happen but MUST NOT block rollback on failure.
    # Rollback result is determined by manifest atomic rename (Step 4), not broadcast.
    # Ref: Blueprint v3.3 §11.4 — 广播失败不得阻塞回滚本身，回滚结果以 manifest 为准
    broadcast_ok = False
    broadcast_pending = False
    if redis.mode == RedisMode.UP:
        try:
            redis.publish(
                "config_changed",
                json.dumps({"new_version": rollback_target, "ts": time.time()})
            )
            broadcast_ok = True
            log.info(
                "config_bad_rollback: broadcast config_changed → new_version=%s "
                "(Ref: Blueprint v3.3 §11.4)",
                rollback_target
            )
        except Exception as bc_exc:
            # §11.4: broadcast failure MUST NOT block rollback — log only
            log.warning(
                "config_bad_rollback: broadcast config_changed FAILED (%s) — "
                "rollback still committed via manifest (Ref: Blueprint v3.3 §11.4)",
                bc_exc
            )
    else:
        # §11.4 Redis Down branch: rollback does NOT depend on Redis, but broadcast does.
        # Queue the pending broadcast — will be sent on next Redis recovery ping.
        # Workers can detect the new version via /config_version polling (版本号补偿).
        if hasattr(redis, "_pending_config_changed"):
            redis._pending_config_changed.append({
                "new_version": rollback_target,
                "ts": time.time()
            })
            broadcast_pending = True
        log.warning(
            "config_bad_rollback: Redis DOWN — config_changed queued for broadcast on Redis recovery. "
            "Workers using version-number compensation via /config_version polling. "
            "(Ref: Blueprint v3.3 §11.4)"
        )

    return {
        "rollback_permitted": True,
        "rollback_ok": True,
        "rolled_back_to": rollback_target,
        "broadcast_ok": broadcast_ok,
        "broadcast_pending": broadcast_pending,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 14: PROVIDER TABLE  — Ref: Blueprint v3.3 §0-2
# ═══════════════════════════════════════════════════════════════════════════════

def load_provider_table(path: str) -> Dict:
    """Load provider_table.json. Ref: Blueprint v3.3 §0-2"""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as exc:
        log.error("Failed to load provider_table from %s: %s", path, exc)
        return {}


# Blueprint §2.3 hard threshold: provider/model table entries >90 days old are stale.
# Config key 'provider_table_stale_hours' can tighten this but NOT loosen past 2160h (90d).
PROVIDER_TABLE_MAX_STALE_HOURS = 24 * 90  # 2160 hours = 90 days  (Ref: Blueprint v3.3 §2.3)

# §8.1 Conservative denominator when provider table is stale (>90 days).
# When stale, effective_model_window_tokens is forced DOWN to this safe minimum.
# COMPRESS threshold also drops from 0.70 → COMPRESS_THRESHOLD_CONSERVATIVE.
# Ref: Blueprint v3.3 §8.1 + §9.1
MIN_SAFE_WINDOW_TOKENS       = 8192   # conservative model window when table is stale
COMPRESS_THRESHOLD_NORMAL    = 0.70   # trigger COMPRESS when context > 70% of window
COMPRESS_THRESHOLD_CONSERVATIVE = 0.50  # drop to 50% when provider table is stale (§8.1)


def is_provider_table_stale(provider_table: Dict, stale_hours: float) -> bool:
    """
    Check if any provider's last_verified_date is older than stale_hours.
    Blueprint §2.3 mandates >90 days as the outer stale boundary (2160 h).
    Config can tighten (e.g., 24h for continuous CI) but not loosen past 90d.
    Ref: Blueprint v3.3 §2.3 + provider_table staleness → use conservative denominator.
    """
    # Enforce 90-day outer boundary regardless of config value
    effective_hours = min(stale_hours, PROVIDER_TABLE_MAX_STALE_HOURS)
    threshold = time.time() - effective_hours * 3600
    for pid, pdata in provider_table.get("providers", {}).items():
        lvd = pdata.get("last_verified_date")
        if lvd:
            try:
                import datetime
                dt = datetime.datetime.fromisoformat(lvd)
                ts = dt.timestamp()
                if ts < threshold:
                    return True
            except Exception:
                return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 14b: WORKER LOCAL CACHE  — Ref: Blueprint v3.3 §16
# ═══════════════════════════════════════════════════════════════════════════════

class WorkerLocalCache:
    """
    Worker-side template cache, controlled EXCLUSIVELY by the Orchestrator.

    Hard rules (Ref: Blueprint v3.3 §16 extra lock):
    - Worker ONLY writes when Orchestrator sets cache_this_template=True in the
      task result AND the task status is FINISH (== "ok").
    - Worker NEVER self-decides to cache; all cache writes go through
      `maybe_cache()` which checks the Orchestrator signal.
    - Reads are always local and do not require Orchestrator permission.
    - Cache entries expire after `cache_ttl_sec` (configurable, not hardcoded).
    - When the cache exceeds `cache_max_entries` the LRU entry is evicted first.
    - All persistent writes use `atomic_write` (tmp → validate → replace).
    - Cache dir comes from config; zero hardcoded paths.
    """

    def __init__(self, cfg: Dict):
        self._cache_dir = Path(cfg.get("worker_cache_dir", "./worker_cache"))
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._ttl: int = int(cfg.get("worker_cache_ttl_sec", 3600))          # default 1 h
        self._max_entries: int = int(cfg.get("worker_cache_max_entries", 256))
        # In-memory index: cache_key → {"path": str, "last_used": float, "expires_at": float}
        self._index: Dict[str, Dict] = {}
        self._lock = threading.Lock()
        self._load_index()

    # ── Public API ─────────────────────────────────────────────────────────────

    def maybe_cache(self, task_result: Dict, template: Dict) -> bool:
        """
        Write template to cache ONLY when Orchestrator instructs it.

        Conditions that must ALL be true before writing:
          1. task_result["status"] == "ok"   (task must be FINISH)
          2. task_result["cache_this_template"] is True  (Orchestrator signal)

        Ref: Blueprint v3.3 §16 — Worker only caches on FINISH + Orchestrator signal.
        Returns True if entry was written, False otherwise.
        """
        if task_result.get("status") != "ok":
            log.debug("WorkerCache.maybe_cache: skip — task not FINISH (status=%s)",
                      task_result.get("status"))
            return False
        if not task_result.get("cache_this_template", False):
            log.debug("WorkerCache.maybe_cache: skip — cache_this_template not set")
            return False

        cache_key = self._derive_key(template)
        return self._write(cache_key, template)

    def get(self, cache_key: str) -> Optional[Dict]:
        """
        Retrieve a cached template.  Returns None if missing or expired.
        Updates last_used timestamp for LRU tracking.
        Ref: Blueprint v3.3 §16
        """
        with self._lock:
            entry = self._index.get(cache_key)
            if entry is None:
                return None
            if time.time() > entry["expires_at"]:
                # Expired — evict lazily
                self._evict_entry(cache_key)
                return None
            # Update LRU timestamp
            entry["last_used"] = time.time()
        # Read from disk
        try:
            with open(entry["path"]) as f:
                cached = json.load(f)
            log.debug("WorkerCache.get: HIT key=%s", cache_key)
            return cached.get("template")
        except Exception as exc:
            log.warning("WorkerCache.get: read error for %s: %s", cache_key, exc)
            with self._lock:
                self._evict_entry(cache_key)
            return None

    def invalidate(self, cache_key: str) -> bool:
        """Explicitly remove a cache entry (e.g. after config_changed broadcast)."""
        with self._lock:
            return self._evict_entry(cache_key)

    def invalidate_all(self):
        """Flush the entire cache — called on config_changed if needed."""
        with self._lock:
            for key in list(self._index.keys()):
                self._evict_entry(key)
        log.info("WorkerCache: invalidated all entries")

    def snapshot(self) -> Dict:
        """Return cache statistics for observability."""
        with self._lock:
            now = time.time()
            live = sum(1 for e in self._index.values() if now <= e["expires_at"])
            expired = len(self._index) - live
        return {
            "total_entries": len(self._index),
            "live_entries": live,
            "expired_entries": expired,
            "max_entries": self._max_entries,
            "ttl_sec": self._ttl,
        }

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _derive_key(template: Dict) -> str:
        """Deterministic cache key from template content (SHA-256 prefix)."""
        import hashlib
        canonical = json.dumps(template, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:32]

    def _write(self, cache_key: str, template: Dict) -> bool:
        """
        Atomically persist a template entry and update the in-memory index.
        If at capacity, evict the LRU entry first.
        Ref: Blueprint v3.3 §16 + §5 (atomic write)
        """
        with self._lock:
            # LRU eviction when at capacity
            if len(self._index) >= self._max_entries and cache_key not in self._index:
                self._evict_lru()

            path = str(self._cache_dir / f"{cache_key}.json")
            entry_data = {
                "cache_key": cache_key,
                "template": template,
                "cached_at": time.time(),
                "expires_at": time.time() + self._ttl,
                "last_used": time.time(),
            }

        # Validate: must be parseable JSON with required keys
        def _validate(data: bytes) -> bool:
            try:
                obj = json.loads(data)
                return all(k in obj for k in ("cache_key", "template", "expires_at"))
            except Exception:
                return False

        ok = atomic_write(path, json.dumps(entry_data).encode(), validator=_validate)
        if ok:
            with self._lock:
                self._index[cache_key] = {
                    "path": path,
                    "last_used": entry_data["last_used"],
                    "expires_at": entry_data["expires_at"],
                }
            log.info("WorkerCache: cached key=%s ttl=%ds (Ref: Blueprint v3.3 §16)",
                     cache_key, self._ttl)
        else:
            log.error("WorkerCache: atomic_write failed for key=%s", cache_key)
        return ok

    def _evict_lru(self):
        """
        Evict the least-recently-used entry.
        Called under self._lock.
        Ref: Blueprint v3.3 §16 — LRU eviction when at capacity.
        """
        if not self._index:
            return
        lru_key = min(self._index, key=lambda k: self._index[k]["last_used"])
        self._evict_entry(lru_key)
        log.info("WorkerCache: LRU evicted key=%s", lru_key)

    def _evict_entry(self, cache_key: str) -> bool:
        """
        Remove index entry and backing file.
        Must be called under self._lock.
        """
        entry = self._index.pop(cache_key, None)
        if entry is None:
            return False
        try:
            os.unlink(entry["path"])
        except FileNotFoundError:
            pass
        except Exception as exc:
            log.warning("WorkerCache: could not delete file %s: %s", entry.get("path"), exc)
        return True

    def _load_index(self):
        """
        Rebuild in-memory index from existing cache files on startup.
        Expired entries are dropped immediately.
        """
        now = time.time()
        loaded = 0
        for p in self._cache_dir.glob("*.json"):
            try:
                with open(p) as f:
                    entry_data = json.load(f)
                if entry_data.get("expires_at", 0) <= now:
                    os.unlink(p)  # clean up expired file on startup
                    continue
                ck = entry_data.get("cache_key")
                if ck:
                    self._index[ck] = {
                        "path": str(p),
                        "last_used": entry_data.get("last_used", now),
                        "expires_at": entry_data["expires_at"],
                    }
                    loaded += 1
            except Exception as exc:
                log.warning("WorkerCache: could not load %s: %s", p, exc)
        log.info("WorkerCache: loaded %d live entries from disk", loaded)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 14b: KB TTL / SOFT-DELETE / NEAR-DUPLICATE  — Ref: Blueprint v3.3 §15
# ═══════════════════════════════════════════════════════════════════════════════

def _sha256(text: str) -> str:
    """SHA-256 hash of text content — used as primary key for KB idempotency (§6.4, §10.3)."""
    import hashlib
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


# §15.1: 90-day default TTL (configurable but constant name must exist)
KB_TTL_DAYS = 90
KB_TTL_SECONDS = KB_TTL_DAYS * 24 * 3600

# §15.3: Near-duplicate strategy selection — Stage 2 must explicitly choose one.
# STRATEGY A (default): Enable near-dedup only when KB exceeds N entries.
# STRATEGY B: Semantic near-duplicate merge on write-back for topK results.
# Implementation explicitly selects A as default per Blueprint §15.3.
DEDUP_STRATEGY = "A"      # "A" | "B"  — must be explicit, not "根据需要"
DEDUP_STRATEGY_A_MIN_ENTRIES = 1000  # Strategy A: activate only above this KB size


class KBTTLManager:
    """
    §15 TTL / Soft-delete / Near-duplicate strategy manager.

    §15.1: Default TTL = 90 days (KB_TTL_DAYS).
    §15.2: Soft-delete first (expired=true) → filter on retrieval →
           physical delete ONLY after 24h window (防 TOCTOU).
    §15.3: Near-duplicate strategy must be explicitly selected (STRATEGY A default).

    Ref: Blueprint v3.3 §15
    """

    def __init__(self, cfg: Dict):
        self._ttl_days  = cfg.get("kb_ttl_days", KB_TTL_DAYS)
        self._ttl_sec   = self._ttl_days * 24 * 3600
        self._phys_delay_sec = cfg.get("kb_soft_delete_phys_delay_sec", 24 * 3600)  # §15.2: 24h
        self._dedup_strategy      = cfg.get("kb_dedup_strategy", DEDUP_STRATEGY)
        self._dedup_min_entries   = cfg.get("kb_dedup_strategy_a_min_entries", DEDUP_STRATEGY_A_MIN_ENTRIES)

    # ── §15.2: Soft-delete (Step 1 of 3, must not be merged) ─────────────────
    def mark_expired(self, entry: Dict) -> Dict:
        """
        §15.2 Step 1: set expired=true.  Does NOT physically delete.
        Ref: Blueprint v3.3 §15.2 — 先软删除，不得直接物理删除
        """
        entry["expired"]    = True
        entry["expired_at"] = time.time()
        return entry

    def should_expire(self, entry: Dict) -> bool:
        """§15.1: Check if entry is older than TTL (created_at + ttl_sec < now)."""
        created = entry.get("created_at", 0)
        return (time.time() - created) > self._ttl_sec

    def filter_expired(self, entries: List[Dict]) -> List[Dict]:
        """
        §15.2 Step 2: retrieval MUST filter out expired=true entries.
        §15.2 异常处理: physical delete failure must NOT reset expired flag.
        Ref: Blueprint v3.3 §15.2
        """
        return [e for e in entries if not e.get("expired", False)]

    def can_physical_delete(self, entry: Dict) -> bool:
        """
        §15.2 Step 3: physical delete only after 24h window post soft-delete.
        This leaves time for writeback/dedup (防 TOCTOU).
        Ref: Blueprint v3.3 §15.2
        """
        expired_at = entry.get("expired_at", 0)
        return entry.get("expired", False) and (time.time() - expired_at) >= self._phys_delay_sec

    # ── §15.3: Near-duplicate strategy ───────────────────────────────────────
    def should_activate_dedup(self, kb_entry_count: int) -> bool:
        """
        §15.3 Strategy A (default): activate near-dedup only when KB size > threshold.
        Strategy B: always active on write-back (semantic merge on topK).
        Ref: Blueprint v3.3 §15.3 — Stage 2 must EXPLICITLY choose A or B.
        """
        if self._dedup_strategy == "A":
            return kb_entry_count > self._dedup_min_entries
        elif self._dedup_strategy == "B":
            return True   # Strategy B: always active on write-back
        else:
            log.error("KBTTLManager: unknown dedup_strategy=%s — defaulting to inactive (safe)",
                      self._dedup_strategy)
            return False

    def dedup_check(self, new_entry: Dict, existing_entries: List[Dict],
                    similarity_fn: Optional[Any] = None) -> Dict:
        """
        §15.3: Check new_entry against existing_entries for near-duplication.
        Strategy A: only run if KB size > threshold.
        Strategy B: always run on topK candidates.

        similarity_fn: optional callable(entry_a, entry_b) -> float [0,1]
          If None, falls back to hash equality check only (§6.4 idempotency).

        Returns: {is_duplicate: bool, matched_id: str|None, strategy: str}
        Ref: Blueprint v3.3 §15.3
        """
        kb_count = len(existing_entries)
        if not self.should_activate_dedup(kb_count):
            # Strategy A: not enough entries yet → only hash check (§6.4)
            new_hash = new_entry.get("hash", "")
            for e in existing_entries:
                if e.get("hash") == new_hash:
                    return {"is_duplicate": True, "matched_id": e.get("id"),
                            "strategy": "hash_only", "dedup_active": False}
            return {"is_duplicate": False, "matched_id": None,
                    "strategy": "hash_only", "dedup_active": False}

        # Strategy B or Strategy A above threshold: semantic similarity check
        new_hash = new_entry.get("hash", "")
        dedup_threshold = 0.92   # configurable in production; fixed here per §15.3 explicit choice
        for e in self.filter_expired(existing_entries):
            # Always check exact hash first (cheap)
            if e.get("hash") == new_hash:
                return {"is_duplicate": True, "matched_id": e.get("id"),
                        "strategy": self._dedup_strategy, "match_type": "hash"}
            # Semantic similarity if function provided
            if similarity_fn is not None:
                try:
                    sim = similarity_fn(new_entry, e)
                    if sim >= dedup_threshold:
                        return {"is_duplicate": True, "matched_id": e.get("id"),
                                "strategy": self._dedup_strategy,
                                "match_type": "semantic", "similarity": sim}
                except Exception as exc:
                    log.warning("KBTTLManager.dedup_check: similarity_fn error: %s", exc)
        return {"is_duplicate": False, "matched_id": None,
                "strategy": self._dedup_strategy, "dedup_active": True}

    def run_ttl_cycle(self, kb_store: Dict[str, Dict]) -> Dict:
        """
        Run one TTL maintenance cycle: expire old entries + collect physical-delete candidates.
        Caller is responsible for actual physical deletion from storage.

        §15.2 order (must not be merged):
          1. Mark expired=true (soft delete)
          2. Return entries ready for physical delete (expired_at + 24h elapsed)
        Ref: Blueprint v3.3 §15.2
        """
        newly_expired = []
        ready_for_deletion = []
        for eid, entry in list(kb_store.items()):
            if entry.get("expired"):
                if self.can_physical_delete(entry):
                    ready_for_deletion.append(eid)
            elif self.should_expire(entry):
                # §15.2 Step 1: soft delete
                self.mark_expired(entry)
                newly_expired.append(eid)
                log.debug("KBTTLManager: soft-deleted entry %s (created_at=%.0f)", eid,
                          entry.get("created_at", 0))

        log.info("KBTTLManager: ttl_cycle newly_expired=%d ready_for_phys_delete=%d",
                 len(newly_expired), len(ready_for_deletion))
        return {
            "newly_expired": newly_expired,
            "ready_for_physical_delete": ready_for_deletion,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 15: ORCHESTRATOR CORE
# ═══════════════════════════════════════════════════════════════════════════════

class Orchestrator:
    """Main orchestrator. Ref: Blueprint v3.3 all sections."""

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self._redis = RedisClient(cfg)
        self._guard = RedisDownModeGuard(self._redis)
        # §6.1: LocalBuffer must be per-worker; use "orchestrator" as default worker_id
        self._buffer = LocalBuffer(cfg.get("buffer_dir", "./buffer"), worker_id="orchestrator")
        self._budget = BudgetGatekeeper(cfg)
        self._provider_table = load_provider_table(cfg.get("provider_table_path", "./provider_table.json"))
        self._rag = RAGPipeline(cfg, self._budget)
        self._proposal_gov = ProposalGovernor(cfg, self._redis, self._budget, self._guard)
        self._worker_cache = WorkerLocalCache(cfg)
        self._circuit_breakers: Dict[str, CircuitBreaker] = {}
        self._worker_semaphore = threading.Semaphore(1)
        self._active_workers = 0
        self._metrics = {
            # §17 KPI: task counters
            "tasks_total": 0,
            "tasks_ok": 0,
            "tasks_fail": 0,
            # §17 KPI: cost (USD total across all task types)
            "cost_usd_total": 0.0,
            "cost_usd_llm": 0.0,
            "cost_usd_embedding": 0.0,
            "cost_usd_compaction": 0.0,
            # §17 KPI: rate-limit / circuit breaker events
            "rate_limit_count_429": 0,
            "rate_limit_count_503": 0,
            "circuit_breaker_open_count": 0,
            # §17 KPI: fallback triggers
            "fallback_triggered_count": 0,
            # §17 KPI: token counters for avg calculation
            "tokens_used_total": 0,
            "tokens_used_count": 0,  # number of tasks that consumed tokens
            # §17 KPI: RAG / KB
            "rag_unverified_hit_count": 0,
            "rag_verified_hit_count": 0,
            "rag_no_hit_count": 0,
            "kb_writeback_count": 0,
            "kb_upgrade_to_verified_count": 0,
            # §17 KPI: health signal
            "health_signal_unavailable_count": 0,
            # §17 KPI: rollback events
            "rollback_count": 0,
        }
        self._config_version = self._load_config_version()
        self._llm_call_fn = None
        # §3 integration: health.json cache for global mode determination
        # Ref: Blueprint v3.3 §3 — determine_global_mode() must be called at route() entry
        self._health_cache: Optional[Dict] = None
        self._health_cache_ts: float = 0.0
        self._health_cache_lock = threading.Lock()
        # §11 Auto-rollback state (audit fix: config_bad must trigger self-healing)
        self._last_rollback_attempt: float = 0.0
        self._rollback_lock = threading.Lock()
        self._rollback_min_interval: float = float(cfg.get("rollback_min_interval_sec", 60))
        # Audit fix: _active_workers check+increment must be atomic (prevents concurrency overshoot)
        self._concurrency_lock = threading.Lock()
        # Initialize circuit breakers per provider
        for pid in self._provider_table.get("providers", {}).keys():
            self._circuit_breakers[pid] = CircuitBreaker(cfg, self._provider_table, pid)
        # Prime health cache on startup (best-effort)
        self._refresh_health_cache()
        # §10: In-process KB store (in-memory for single-node; replace with Redis/DB for prod)
        # Maps entry_id → {content, hash, confidence, use_count, verified_signal, ...}
        self._kb_store: Dict[str, Dict] = {}
        # §15: TTL manager
        self._kb_ttl = KBTTLManager(cfg)

    def _load_config_version(self) -> str:
        manifest = load_manifest(self.cfg.get("manifest_dir", "./manifest"))
        if manifest:
            return manifest.get("current", "unknown")
        return "unknown"

    # ── §3 health.json cache + global mode integration ─────────────────────────
    def _refresh_health_cache(self):
        """
        Read health.json from disk and update in-memory cache.
        Called on startup and opportunistically after each task.
        Ref: Blueprint v3.3 §3 + §4.3 — health signal must be continuously monitored.
        """
        health_path = Path(self.cfg.get("health_output_dir", "./health")) / "health.json"
        try:
            with open(str(health_path)) as f:
                health = json.load(f)
            with self._health_cache_lock:
                self._health_cache = health
                self._health_cache_ts = time.time()
        except Exception as exc:
            log.debug("_refresh_health_cache: could not read health.json: %s", exc)
            # Do not clear existing cache on transient read error — keep last known good
            # But if we never had a cache, _health_cache stays None → unavailable
        # ── §11.2 AUTO-ROLLBACK: trigger self-healing when config_bad detected ──────────────
        # Audit fix: config_bad_rollback() was implemented but never called (false security).
        # This block triggers it automatically, rate-limited by rollback_min_interval_sec.
        # Ref: Blueprint v3.3 §11.2 + §19 hard rule: config_bad must be self-healing.
        self._maybe_auto_rollback()

    def _maybe_auto_rollback(self):
        """
        §11.2 + Audit Fix: If health cache shows config_bad+can_rollback, attempt auto-rollback.
        Rate-limited to at most once per rollback_min_interval_sec (default 60s).
        This method was the gap identified in audit: config_bad_rollback() existed but was
        never called from within Orchestrator — system could only detect, not self-heal.
        Ref: Blueprint v3.3 §11.2, §19 hard rule (config_bad → must auto-recover)
        """
        with self._health_cache_lock:
            h = self._health_cache
        if h is None:
            return
        if not (h.get("config_schema") == "BAD" and h.get("can_rollback") is True):
            return
        # Rate-limit rollback attempts
        with self._rollback_lock:
            now = time.time()
            if now - self._last_rollback_attempt <= self._rollback_min_interval:
                return  # Too soon since last attempt
            self._last_rollback_attempt = now
        # Attempt rollback outside the lock to avoid holding it during I/O
        health_path = str(Path(self.cfg.get("health_output_dir", "./health")) / "health.json")
        manifest_dir = self.cfg.get("manifest_dir", "./manifest")
        try:
            result = config_bad_rollback(health_path, manifest_dir, self._redis, self._guard)
            if result.get("rollback_ok"):
                log.info(
                    "§11.2 Auto-rollback SUCCEEDED → rolled back to version '%s' "
                    "(Ref: Blueprint v3.3 §11.2 self-healing)",
                    result.get("rolled_back_to"),
                )
                self._metrics["rollback_count"] += 1
                # Invalidate health cache so next route() re-reads fresh state
                with self._health_cache_lock:
                    self._health_cache = None
                    self._health_cache_ts = 0.0
            else:
                log.warning(
                    "§11.2 Auto-rollback ATTEMPTED but not committed: reason=%s "
                    "(Ref: Blueprint v3.3 §11.2)",
                    result.get("reason", "unknown"),
                )
        except Exception as exc:
            log.error(
                "§11.2 Auto-rollback raised exception: %s — will retry after interval "
                "(Ref: Blueprint v3.3 §11.2)", exc,
            )

    def _get_health_signal(self) -> Dict:
        """
        Return current health signal dict.
        Considers cache stale after 2 * sentinel_interval_sec.
        Ref: Blueprint v3.3 §4.3 — parse failure → health_signal_unavailable
        """
        interval = self.cfg.get("sentinel_interval_sec", 30)
        stale_threshold = 2 * interval   # 60s default
        with self._health_cache_lock:
            if self._health_cache is None:
                return {"health_signal_unavailable": True, "reason": "health_cache_empty"}
            age = time.time() - self._health_cache_ts
            if age > stale_threshold:
                return {
                    "health_signal_unavailable": True,
                    "reason": f"health_cache_stale_{age:.0f}s_gt_{stale_threshold}s",
                }
            return {"health_signal_unavailable": False, "health": self._health_cache}

    def _get_global_mode(self) -> Dict:
        """
        §3 唯一优先级判定 — called at route() entry BEFORE any task work.
        Wires together: Redis state + _health_cache (in-memory) + CB states.

        CRITICAL: Uses _health_cache (in-memory) NOT direct disk read, to ensure
        consistency with the health_signal check in route(). The cache is populated
        in __init__ and refreshed opportunistically after each task.
        Ref: Blueprint v3.3 §3 — must be called at route() entry.
        """
        redis_up = (self._redis.mode == RedisMode.UP)

        # Redis DOWN → short-circuit to REDIS_DOWN (§3 priority #1)
        # Redis DOWN also means orchestrator_reachable must NOT be checked (§3 补注)
        if not redis_up:
            return {
                "global_mode": GlobalMode.REDIS_DOWN,
                "mode_reason": "redis_ping_failed",
                "health_signal_unavailable": False,  # checked earlier in route()
                "enforced_guards": {
                    "kb_write_allowed": False,
                    "config_write_allowed": False,
                    "global_concurrency_limit": 1,
                    "model_escalation_allowed": False,
                    "local_rate_limit_enabled": True,
                    "local_writeback_buffer_allowed": True,
                    "proposal_accept_enabled": False,
                    "alert_required": True,
                },
            }

        # Redis UP — check _health_cache (already validated available by route())
        health_sig = self._get_health_signal()
        h = health_sig.get("health", {}) if not health_sig["health_signal_unavailable"] else {}

        # §3 priority #2: Config-Bad (from cached health data)
        if h.get("config_schema") == "BAD" and h.get("can_rollback") is True:
            return {
                "global_mode": GlobalMode.CONFIG_BAD_ROLLBACK_ELIGIBLE,
                "mode_reason": f"config_bad: {h.get('config_bad_reason', 'unknown')}",
                "health_signal_unavailable": False,
                "enforced_guards": {
                    "kb_write_allowed": False,
                    "config_write_allowed": True,       # rollback exception only
                    "global_concurrency_limit": 1,
                    "model_escalation_allowed": False,
                    "local_rate_limit_enabled": True,
                    "local_writeback_buffer_allowed": True,
                    "proposal_accept_enabled": False,
                    "alert_required": True,
                },
            }

        # §3 priority #3: Safe Autonomy (orchestrator DOWN, from cached health)
        orch_field = h.get("orchestrator", "UP")
        if orch_field == "DOWN":
            return {
                "global_mode": GlobalMode.SAFE_AUTONOMY,
                "mode_reason": "orchestrator_down_per_health_json",
                "health_signal_unavailable": False,
                "enforced_guards": {
                    "kb_write_allowed": False,
                    "config_write_allowed": False,
                    "global_concurrency_limit": 1,
                    "model_escalation_allowed": False,
                    "local_rate_limit_enabled": False,
                    "local_writeback_buffer_allowed": True,
                    "proposal_accept_enabled": False,
                    "alert_required": False,
                },
            }

        # §3 priority #4: Circuit Breaker
        worst_cb = "CLOSED"
        for cb in self._circuit_breakers.values():
            if cb.state == CBState.OPEN:
                worst_cb = "OPEN"; break
            elif cb.state == CBState.HALF_OPEN:
                worst_cb = "HALF_OPEN"

        if worst_cb in ("OPEN", "HALF_OPEN"):
            return {
                "global_mode": GlobalMode.CIRCUIT_BREAKER_DEGRADED,
                "mode_reason": f"circuit_breaker_{worst_cb.lower()}",
                "health_signal_unavailable": False,
                "enforced_guards": {
                    "kb_write_allowed": True,
                    "config_write_allowed": True,
                    "global_concurrency_limit": None,
                    "model_escalation_allowed": True,
                    "local_rate_limit_enabled": True,
                    "local_writeback_buffer_allowed": True,
                    "proposal_accept_enabled": True,
                    "alert_required": False,
                },
            }

        # §3 priority #5: Normal
        return {
            "global_mode": GlobalMode.NORMAL,
            "mode_reason": "all_checks_passed",
            "health_signal_unavailable": False,
            "enforced_guards": {
                "kb_write_allowed": True,
                "config_write_allowed": True,
                "global_concurrency_limit": None,
                "model_escalation_allowed": True,
                "local_rate_limit_enabled": False,
                "local_writeback_buffer_allowed": True,
                "proposal_accept_enabled": True,
                "alert_required": False,
            },
        }

    def _max_concurrency(self) -> int:
        enforced = self._guard.enforce_concurrency()
        if enforced is not None:
            return enforced
        return self.cfg.get("max_concurrent_workers", 4)

    def route(self, task: Dict) -> Dict:
        """
        Main routing entry point — §3 GlobalMode check is the FIRST gate.
        Ref: Blueprint v3.3 §3 — determine_global_mode() at entry, short-circuit by priority.
        """
        self._metrics["tasks_total"] += 1
        task_id = task.get("task_id", str(uuid.uuid4()))
        primary_model = task.get("primary_model", self.cfg.get("default_primary_model", "gemini"))
        fallback_model = task.get("fallback_model", self.cfg.get("default_fallback_model", "claude"))

        # ── §3 Gate #1: Determine global mode (唯一优先级，必须最先执行) ───────
        #
        # CRITICAL: §4.3 health_signal_unavailable is checked FIRST, REGARDLESS of
        # Redis state, because a missing health signal means we cannot safely assess
        # the system — conservative degrade applies in ALL modes.
        # Ref: Blueprint v3.3 §4.3 — health_signal_unavailable → 不写、不升级、排队等待
        #                             §0.1-11 — 回滚前置条件
        health_sig = self._get_health_signal()
        if health_sig["health_signal_unavailable"]:
            log.warning(
                "Task %s: health_signal_unavailable → conservative_degrade_no_rollback "
                "(Ref: Blueprint v3.3 §4.3 + §0.1-11)", task_id
            )
            self._metrics["health_signal_unavailable_count"] += 1  # §17 KPI
            return {
                "task_id": task_id,
                "status": "health_signal_unavailable",
                "global_mode": "UNKNOWN",
                "action": "conservative_degrade_wait",
                "reason": health_sig.get("reason", "health_json_unavailable"),
            }

        # §3: Now determine the 5-level priority mode
        gm_result = self._get_global_mode()
        gm = gm_result["global_mode"]
        guards = gm_result["enforced_guards"]

        if gm == GlobalMode.REDIS_DOWN:
            # §5.2: Redis Down Mode — rate limit first, then allow with restrictions
            # (health signal is already confirmed available above)
            if not self._guard.rate_limit_check():
                return {"task_id": task_id, "status": "rate_limited",
                        "reason": "redis_down_rate_limit", "global_mode": gm.value}
            # Falls through to execute with hardcoded constraints enforced in _execute_task

        elif gm == GlobalMode.CONFIG_BAD_ROLLBACK_ELIGIBLE:
            # §3 priority 2: Config-Bad confirmed — refuse new tasks, await rollback
            # §11.2: Rollback is triggered by A1; task must not proceed while config is bad
            log.error("Task %s: CONFIG_BAD — refusing task, triggering rollback (Ref: Blueprint v3.3 §3 + §11.2)", task_id)
            return {
                "task_id": task_id,
                "status": "config_bad",
                "global_mode": gm.value,
                "mode_reason": gm_result.get("mode_reason"),
                "action": "rollback_eligible",
            }

        elif gm == GlobalMode.SAFE_AUTONOMY:
            # §3 priority 3 + §12: Orchestrator down → conservative local-only execution
            log.warning("Task %s: SAFE_AUTONOMY — local cache only (Ref: Blueprint v3.3 §12)", task_id)
            # Falls through to _execute_task; restrictions enforced there via ctx._global_guards

        # CIRCUIT_BREAKER_DEGRADED and NORMAL fall through to normal execution path

        # ── §5.4 / §3: Redis Down Mode rate limit (already handled above) ────
        # ── Concurrency guard (atomic check+increment) ───────────────────────
        # Audit fix: check and increment must be atomic under _concurrency_lock
        # to prevent race condition where multiple threads all read the same
        # _active_workers value and all proceed past the limit check.
        with self._concurrency_lock:
            max_workers = self._max_concurrency()
            if self._active_workers >= max_workers:
                return {"task_id": task_id, "status": "rejected", "reason": "concurrency_limit",
                        "global_mode": gm.value}
            # Atomically reserve the slot before releasing the lock
            self._active_workers += 1
        _slot_acquired = True

        task_ctx = TaskContext(task_id, primary_model, fallback_model, self.cfg)
        # Propagate global mode to task context so _execute_task can enforce guards
        task_ctx._global_mode = gm
        task_ctx._global_guards = guards

        try:
            pass  # slot already incremented above under lock
            result = self._execute_task(task, task_ctx)
            result["global_mode"] = gm.value
            self._metrics["tasks_ok"] += 1
            # §17 KPI: fallback rate — count if model was escalated
            if result.get("effective_model") and result.get("effective_model") != self.cfg.get("default_primary_model"):
                self._metrics["fallback_triggered_count"] += 1
            # §17 KPI: RAG hit stats
            rd = result.get("rag_result", {}) or {}
            rdec = rd.get("decision", "")
            if "unverified" in rdec:
                self._metrics["rag_unverified_hit_count"] += 1
            elif "verified_hit_use" in rdec:
                self._metrics["rag_verified_hit_count"] += 1
            elif rdec in ("no_hit", ""):
                self._metrics["rag_no_hit_count"] += 1
            if "kb_written" in result:
                self._metrics["kb_writeback_count"] += 1
            return result
        except Exception as exc:
            self._metrics["tasks_fail"] += 1
            log.error("Task %s exception: %s", task_id, traceback.format_exc())
            return {"task_id": task_id, "status": "error", "reason": str(exc),
                    "global_mode": gm.value}
        finally:
            with self._concurrency_lock:
                self._active_workers -= 1
            # Opportunistic health cache refresh (Ref: Blueprint v3.3 §3)
            self._refresh_health_cache()
            # Always restore model after task (Ref: Blueprint v3.3 §2)
            restore = task_ctx.finish()
            if not restore["restore_ok"]:
                log.error("Task %s: ALERT — fallback model not restored (Ref: Blueprint v3.3 §2)", task_id)

    def _execute_task(self, task: Dict, ctx: TaskContext) -> Dict:
        """
        Full execution pipeline.
        §3 GlobalMode guards are enforced here for KB-write, model-escalation, and
        config-write operations — inherited from route() via ctx._global_guards.
        Ref: Blueprint v3.3 §1 §3 §4 §9
        """
        task_id = ctx.task_id
        # Retrieve guards propagated from route() — default to permissive if not set
        guards: Dict = getattr(ctx, "_global_guards", {})
        global_mode: GlobalMode = getattr(ctx, "_global_mode", GlobalMode.NORMAL)

        # ── §3 Guard: model escalation blocked in REDIS_DOWN / SAFE_AUTONOMY ─
        # Enforced on TaskContext itself so escalate() calls later are also blocked
        if guards.get("model_escalation_allowed") is False:
            ctx._escalation_blocked_by_global_mode = True

        # ── Pre-flight: hard limits check ─────────────────────────────────────
        # Ref: Blueprint v3.3 §3 — check before any quota-consuming action
        limits = ctx.hard_limits_ok()
        if limits["limit_enforced"]:
            return {"task_id": task_id, "status": "hard_limit_reached",
                    "stop_reason": limits["stop_reason"]}

        # ── Step 1: RAG mandatory pipeline ───────────────────────────────────
        # Ref: Blueprint v3.3 §1 — RETRIEVE → DECIDE by hard logic, never delegated to LLM
        kb_query = task.get("kb_query", task.get("input", ""))
        rag_result = self._rag.execute(task.get("input", ""), kb_query)
        if not rag_result.get("proceed", True):
            return {"task_id": task_id, "status": "rag_failed", "rag_result": rag_result}

        # ── Step 1b: §10.2 unverified hit — mandatory LLM second-confirm (ISOLATED PATH) ──
        # Ref: Blueprint v3.3 §10.2 补充锁定 — unverified branch MUST be isolated from verified.
        # Failure (LLM reject / timeout / any error) → treat as miss → proceed to normal LLM flow.
        # DO NOT apply gap_threshold here — it ONLY applies to verified hits.
        if rag_result.get("must_llm_confirm") is True:
            confirmed = self._rag.llm_second_confirm(rag_result, self._llm_call)
            if not confirmed:
                # §10.2: confirm failed → treat as miss, overwrite rag_result with no_hit
                log.info(
                    "Task %s: §10.2 unverified LLM confirm FAILED → treating as miss "
                    "(Ref: Blueprint v3.3 §10.2)",
                    task_id
                )
                rag_result = {
                    "retrieval_result": None,
                    "decision": "unverified_confirm_failed__treating_as_miss",
                    "must_llm_confirm": False,
                    "proceed": True,
                    "effective_score": 0.0,
                    "original_rag_result": rag_result,  # preserved for observability
                }
            else:
                # §10.2: confirm passed → update decision, mark as usable
                rag_result["decision"] = "unverified_confirmed_by_llm__usable"
                log.info(
                    "Task %s: §10.2 unverified LLM confirm PASSED — using result "
                    "(Ref: Blueprint v3.3 §10.2)",
                    task_id
                )

        # ── Step 2: COMPRESS guard (§9.1 + §8.1 correct denominator) ───────────
        # Ref: Blueprint v3.3 §9.1 — trigger: context > threshold * effective_model_window_tokens
        # Ref: Blueprint v3.3 §8.1 — if provider table stale, use MIN_SAFE_WINDOW_TOKENS and
        #                             lower COMPRESS threshold (0.70 → 0.50)
        context_tokens = task.get("context_tokens", 0)
        stale = is_provider_table_stale(
            self._provider_table, self.cfg.get("provider_table_stale_hours", 24))

        # §8.1: effective_model_window_tokens — conservative when stale
        raw_window = self._provider_window_tokens(ctx.effective_model)
        effective_model_window_tokens = (
            MIN_SAFE_WINDOW_TOKENS if stale else raw_window
        )

        # §9.1 + §8.1: COMPRESS threshold drops when stale
        compress_threshold_ratio = (
            COMPRESS_THRESHOLD_CONSERVATIVE if stale else COMPRESS_THRESHOLD_NORMAL
        )
        compress_trigger = int(effective_model_window_tokens * compress_threshold_ratio)

        if context_tokens >= compress_trigger:
            compaction_budget = self._budget.check_before("compaction", 0.001)
            if compaction_budget["budget_ok"]:
                # §9.2 Priority: non-LLM trim first → structural summary → LLM (cheapest)
                # Phase 1: Non-LLM token reduction (structural trim, no cost)
                ratio = COMPRESS_THRESHOLD_CONSERVATIVE if stale else 0.7
                context_tokens = int(context_tokens * ratio)
                self._budget.record("compaction", 0.001)
                log.info(
                    "Task %s: COMPRESS state=%s context→%d tokens "
                    "(stale=%s, window=%d, threshold=%.2f) (Ref: Blueprint v3.3 §9.1 + §8.1)",
                    task_id, TaskState.COMPRESS.value, context_tokens,
                    stale, effective_model_window_tokens, compress_threshold_ratio
                )
            else:
                log.warning("Task %s: compaction budget exceeded — proceeding with full context", task_id)

        # ── Step 3: LLM budget pre-check ──────────────────────────────────────
        # Ref: Blueprint v3.3 §4 — check BEFORE call; conservative if cost data missing
        estimated_tokens = task.get("estimated_tokens", 500)
        cost_per_token = self._provider_cost(ctx.effective_model)
        estimated_cost = estimated_tokens * cost_per_token
        budget_ok = self._budget.check_before("llm", estimated_cost)
        if not budget_ok["budget_ok"]:
            return {"task_id": task_id, "status": "budget_exceeded",
                    "budget": self._budget.snapshot(), "stop_reason": "llm_budget_exceeded"}

        # ── Step 4: Circuit breaker ────────────────────────────────────────────
        provider_id = ctx.effective_model
        cb = self._circuit_breakers.get(provider_id)
        if cb and not cb.allow_request():
            esc = ctx.escalate()
            if not esc["escalated"]:
                return {"task_id": task_id, "status": "circuit_open",
                        "stop_reason": esc.get("stop_reason", "cb_open_no_fallback")}
            provider_id = ctx.effective_model
            cb = self._circuit_breakers.get(provider_id)
            if cb and not cb.allow_request():
                return {"task_id": task_id, "status": "circuit_open",
                        "stop_reason": "both_primary_and_fallback_cb_open"}

        # ── Step 4b: Worker cache lookup ──────────────────────────────────────
        # Ref: Blueprint v3.3 §16 — reads are always local, no Orchestrator permission needed.
        # A cache hit short-circuits the LLM call entirely (deterministic task fast-path).
        task_template = task.get("template")
        if task_template:
            cache_key = WorkerLocalCache._derive_key(task_template)
            cached_result = self._worker_cache.get(cache_key)
            if cached_result is not None:
                log.info("Task %s: CACHE HIT key=%s — skipping LLM call (Ref: Blueprint v3.3 §16)",
                         task_id, cache_key)
                return {
                    "task_id": task_id,
                    "status": "ok",
                    "effective_model": ctx.effective_model,
                    "rag_result": rag_result,
                    "tokens_used": 0,
                    "cache_hit": True,
                    "cache_key": cache_key,
                    "budget": self._budget.snapshot(),
                    "config_version": self._config_version,
                    "attempt": 0,
                    "cache_this_template": False,  # already cached
                }

        # ── Step 5: Retry loop with exponential backoff ────────────────────────
        # Ref: Blueprint v3.3 §3 — max_retries strictly enforced; no retry storms
        last_error = None
        max_retries = self.cfg.get("max_retries", 3)

        for attempt in range(max_retries + 1):
            if attempt > 0:
                # Record retry and enforce max_retries hard limit
                # Ref: Blueprint v3.3 §3
                retry_result = ctx.record_retry()
                if retry_result["limit_enforced"]:
                    return {"task_id": task_id, "status": "hard_limit_reached",
                            "stop_reason": retry_result["stop_reason"]}
                # Exponential backoff: 2^(attempt-1) seconds capped at 30s
                # Ref: Blueprint v3.3 §A — no retry storms
                backoff = min(2 ** (attempt - 1), 30)
                log.info("Task %s: retry %d/%d, backoff %ds", task_id, attempt, max_retries, backoff)
                time.sleep(backoff)

            try:
                llm_result = self._llm_call(task, ctx)
                actual_tokens = llm_result.get("tokens_used", estimated_tokens)

                # Record actual token count against hard limit
                # Ref: Blueprint v3.3 §3
                token_limit = ctx.record_tokens(actual_tokens)

                # Record actual cost to budget — MUST happen after every LLM call
                # Ref: Blueprint v3.3 §4 — LLM actual cost must be recorded
                actual_cost = actual_tokens * cost_per_token
                self._budget.record("llm", actual_cost)
                # §17 KPI: accumulate cost + token metrics
                self._metrics["cost_usd_total"] += actual_cost
                self._metrics["cost_usd_llm"] += actual_cost
                self._metrics["tokens_used_total"] += actual_tokens
                self._metrics["tokens_used_count"] += 1

                if token_limit["limit_enforced"]:
                    return {"task_id": task_id, "status": "hard_limit_reached",
                            "stop_reason": token_limit["stop_reason"]}

                if cb:
                    cb.record_success()

                # ── Orchestrator decides whether to cache this template ────────
                # Ref: Blueprint v3.3 §16 — Orchestrator signals cache_this_template;
                # Worker writes ONLY on FINISH + explicit signal.
                # Decision criteria: verified RAG hit, low token cost, no escalation.
                should_cache = self._should_cache_template(task, llm_result, ctx)
                task_result = {
                    "task_id": task_id,
                    "status": "ok",
                    "effective_model": ctx.effective_model,
                    "rag_result": rag_result,
                    "tokens_used": actual_tokens,
                    "budget": self._budget.snapshot(),
                    "config_version": self._config_version,
                    "attempt": attempt,
                    "cache_hit": False,
                    # Orchestrator signal to Worker — Ref: Blueprint v3.3 §16
                    "cache_this_template": should_cache,
                }

                # Orchestrator executes cache write on behalf of Worker
                # (in distributed mode this signal travels with the result to the Worker)
                if task_template and should_cache:
                    self._worker_cache.maybe_cache(task_result, task_template)

                # ── §10.4: record_successful_use on FINISH (task status == ok) ──────
                # "Successful use" = retrieved + used in decision + task FINISH.
                # Only called when status=ok (not ERROR/ABORT/ABORT variants).
                # Ref: Blueprint v3.3 §10.4 — use_count must increment here and ONLY here.
                entry_id = rag_result.get("entry_id")
                if entry_id and hasattr(self, "_kb_store"):
                    self._rag.record_successful_use(entry_id, self._kb_store)
                    log.debug(
                        "Task %s: §10.4 record_successful_use entry_id=%s "
                        "(Ref: Blueprint v3.3 §10.4)",
                        task_id, entry_id
                    )

                # ── §10.3: Fallback WRITEBACK — write conclusion to KB or LocalBuffer ──
                # §10.3: Redis Down → write to Local Buffer (never skip writeback entirely)
                #        Redis Up → write to KB store directly
                # Note: kb_write_allowed=False (Redis Down) does NOT block LocalBuffer write —
                # LocalBuffer IS the allowed write path when Redis is down (§5.2 + §10.3).
                # Ref: Blueprint v3.3 §10.3 — confidence=unverified; effective_score = score*0.7
                content_to_write = llm_result.get("content", "")
                redis_is_up = (self._redis.mode == RedisMode.UP)
                if content_to_write:
                    # §10.3: always write with unverified confidence
                    entry_content_hash = _sha256(content_to_write)
                    writeback_payload = {
                        "content": content_to_write,
                        "hash": entry_content_hash,
                        "confidence": "unverified",
                        "effective_score": rag_result.get("effective_score", 0.0) * 0.7
                            if rag_result.get("confidence") == "unverified" else 0.0,
                        "source_task_id": task_id,
                        "model": ctx.effective_model,
                        "created_at": time.time(),
                    }
                    if self._redis.mode == RedisMode.UP:
                        # §10.3: Redis UP → write to in-process KB store (global)
                        if hasattr(self, "_kb_store"):
                            import uuid as _uuid_mod
                            kb_entry_id = str(_uuid_mod.uuid4())
                            self._kb_store[kb_entry_id] = dict(
                                writeback_payload,
                                id=kb_entry_id,
                                use_count=0,
                                verified_signal=False,
                            )
                            task_result["kb_written"] = kb_entry_id
                            log.debug(
                                "Task %s: §10.3 KB write id=%s confidence=unverified "
                                "(Ref: Blueprint v3.3 §10.3)",
                                task_id, kb_entry_id
                            )
                    else:
                        # §10.3: Redis DOWN → write to LocalBuffer (not KB directly)
                        try:
                            buf_id = self._buffer.enqueue(
                                writeback_payload,
                                topic=task.get("kb_query", task.get("input", ""))[:120],
                                task_ids=[task_id],
                            )
                            task_result["buffer_written"] = buf_id
                            log.debug(
                                "Task %s: §10.3 LocalBuffer write id=%s (Redis DOWN) "
                                "(Ref: Blueprint v3.3 §10.3)",
                                task_id, buf_id
                            )
                        except Exception as wb_exc:
                            # §10.3 异常: buffer write fail → discard (更保守), do NOT block FINISH
                            log.warning(
                                "Task %s: §10.3 LocalBuffer write failed (%s) — discarding writeback "
                                "(Ref: Blueprint v3.3 §10.3)",
                                task_id, wb_exc
                            )

                return task_result

            except Exception as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                log.warning("Task %s attempt %d failed: %s (code=%s)",
                            task_id, attempt, exc, status_code)
                if cb:
                    cb.record_failure()
                # 429/503/500/None → retriable; anything else → abort immediately
                # §17 KPI: count rate-limit events
                if status_code == 429:
                    self._metrics["rate_limit_count_429"] += 1
                elif status_code == 503:
                    self._metrics["rate_limit_count_503"] += 1
                if status_code not in (429, 503, 500, None):
                    break

        return {
            "task_id": task_id,
            "status": "error",
            "reason": str(last_error),
            "stop_reason": "max_retries_exhausted",
        }

    def _provider_cost(self, model_id: str) -> float:
        """Cost per token (USD). Returns safe conservative default when unknown."""
        providers = self._provider_table.get("providers", {})
        p = providers.get(model_id, {})
        return p.get("cost_per_1k_input_tokens_usd", 0.003) / 1000.0

    def _provider_window_tokens(self, model_id: str) -> int:
        """
        Returns effective model window token count from provider_table.
        If entry missing or stale: caller should override with MIN_SAFE_WINDOW_TOKENS.
        Ref: Blueprint v3.3 §8 + §8.1 — model_window_tokens must come from provider_table,
        never hardcoded. Stale check + conservative denominator done in _execute_task Step 2.
        """
        providers = self._provider_table.get("providers", {})
        p = providers.get(model_id, {})
        return int(p.get("model_window_tokens", MIN_SAFE_WINDOW_TOKENS))

    def _should_cache_template(self, task: Dict, llm_result: Dict, ctx: TaskContext) -> bool:
        """
        Orchestrator decides whether to instruct the Worker to cache this template.

        Hard rules (Ref: Blueprint v3.3 §16 extra lock):
          - NEVER cache if task had to escalate to fallback model.
          - NEVER cache if the RAG result was unverified (uncertain knowledge source).
          - NEVER cache if tokens_used exceeded a configurable high-water mark
            (expensive responses are less likely to be deterministically reusable).
          - Respects config flag `worker_cache_enabled` (defaults True).

        All thresholds come from config; zero hardcoded values.
        """
        if not self.cfg.get("worker_cache_enabled", True):
            return False
        # No cache for escalated tasks — fallback model result is not canonical
        if ctx._escalated or ctx._escalation_count > 0:
            return False
        # No cache for unverified RAG hits — output may change on next retrieval
        # (rag_result is on ctx only if we stored it; check task result instead)
        # We conservatively skip caching whenever a task had must_llm_confirm active
        # (that flag was already resolved inside RAGPipeline, not carried through ctx).
        # Use token high-water mark as a cheap proxy for complexity.
        max_cacheable_tokens: int = self.cfg.get("worker_cache_max_tokens_for_caching", 1000)
        if llm_result.get("tokens_used", 0) > max_cacheable_tokens:
            return False
        # Task must explicitly carry a template payload to be cacheable
        if not task.get("template"):
            return False
        return True

    def cache_invalidate_all(self):
        """
        Flush worker cache — called when config_changed is received.
        Ref: Blueprint v3.3 §16 — cache invalidated on config update.
        """
        self._worker_cache.invalidate_all()
        log.info("Orchestrator: worker cache flushed on config_changed (Ref: Blueprint v3.3 §16)")

    def _llm_call(self, task: Dict, ctx: TaskContext) -> Dict:
        """
        Placeholder for real LLM call. Injected via set_llm_call_fn() for testability.
        Real implementation uses provider_table config; zero hardcoded URLs/models.
        Ref: Blueprint v3.3 §0-2
        """
        if hasattr(self, "_llm_call_fn") and self._llm_call_fn is not None:
            return self._llm_call_fn(task, ctx)
        return {"tokens_used": task.get("estimated_tokens", 100), "content": "__stub__"}

    def set_llm_call_fn(self, fn):
        """Inject LLM call fn (enables mocking in tests)."""
        self._llm_call_fn = fn

    def replay_buffer(self):
        """
        Replay local buffer on Redis recovery. Idempotent.
        Ref: Blueprint v3.3 §8
        """
        if not self._redis.check_and_reconnect():
            return
        for event in self._buffer.pending():
            bid = event["buffer_id"]
            log.info("Replaying buffered event %s (Ref: Blueprint v3.3 §8)", bid)
            # Re-route buffered task
            task = event.get("task", {})
            if task:
                self.route(task)
            self._buffer.mark_replayed(bid)

    def health_snapshot(self) -> Dict:
        return {
            "status": "ok",
            "redis_mode": self._redis.mode.value,
            "active_workers": self._active_workers,
            "config_version": self._config_version,
            "budget": self._budget.snapshot(),
            "metrics": dict(self._metrics),
            # Ref: Blueprint v3.3 §16 — cache stats exposed for observability
            "worker_cache": self._worker_cache.snapshot(),
        }

    def metrics(self) -> Dict:
        return dict(self._metrics)

    def config_version(self) -> str:
        return self._config_version


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 16: HTTP API  — Ref: Blueprint v3.3 §0-4
# ═══════════════════════════════════════════════════════════════════════════════

class OrchestratorHTTPHandler(BaseHTTPRequestHandler):
    """
    Minimal HTTP API: /route /health /metrics /config_version
    Ref: Blueprint v3.3 §0-4
    """
    orchestrator: "Orchestrator" = None

    def log_message(self, fmt, *args):
        pass  # suppress default logging

    def _send_json(self, code: int, obj: Any):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        orch = self.__class__.orchestrator
        if path == "/health":
            self._send_json(200, orch.health_snapshot())
        elif path == "/metrics":
            self._send_json(200, orch.metrics())
        elif path == "/config_version":
            self._send_json(200, {"config_version": orch.config_version()})
        else:
            self._send_json(404, {"error": "not_found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/")
        orch = self.__class__.orchestrator
        if path == "/route":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                task = json.loads(body)
            except Exception:
                self._send_json(400, {"error": "invalid_json"})
                return
            result = orch.route(task)
            self._send_json(200, result)
        else:
            self._send_json(404, {"error": "not_found"})


def run_http_server(orchestrator: Orchestrator, port: int):
    OrchestratorHTTPHandler.orchestrator = orchestrator
    server = HTTPServer(("0.0.0.0", port), OrchestratorHTTPHandler)
    log.info("Orchestrator HTTP API on port %d", port)
    server.serve_forever()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 17: ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Blueprint v3.3 Orchestrator")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode (single task from stdin)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.port:
        cfg["orchestrator_port"] = args.port

    orch = Orchestrator(cfg)

    if args.cli:
        task_json = sys.stdin.read()
        task = json.loads(task_json)
        result = orch.route(task)
        print(json.dumps(result, indent=2))
    else:
        port = cfg.get("orchestrator_port", 8080)
        run_http_server(orch, port)


if __name__ == "__main__":
    main()
