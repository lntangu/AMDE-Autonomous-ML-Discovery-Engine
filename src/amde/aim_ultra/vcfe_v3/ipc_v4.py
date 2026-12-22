"""FIX-009 — End-to-end strict OS-process JSON-lines IPC boundary for ALL candidate strategies.

Zero in-process `CandidateSessionProxy`, zero Python callbacks closing over `PrivilegedCaseAuthorityV4`!
Every single candidate algorithm runs inside a fresh isolated subprocess (`shell=False`, scrubbed env,
isolated empty temporary `cwd`, `PYTHONPATH=src/` only, bounded JSON-lines frames, forbidden-key guard,
label-free errors, timeout + kill cleanup).

Honest security scope declaration:
- `process_isolation`: `"SEPARATE_OS_PROCESS"` (blocks Python closures, `gc.get_objects()`, parent
  frames, `HiddenCaseSpecV4`, `token_secret`, env secrets, and cross-case state).
- `syscall_isolation`: `"NOT_AVAILABLE_SUBPROCESS_ONLY"` (does NOT claim VM, gVisor, seccomp-bpf,
  or AppContainer isolation against native OS/kernel exploits on bare Windows/CI).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hmac
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping

from ..contracts import ContractValidationError, strict_canonical_json, strict_json_loads
from ..resource_v2 import scrub_environment
from .benchmark import PUBLIC_BASELINE_FIELDS_V3, PUBLIC_INTERVENTION_FIELDS_V3
from .benchmark_v4 import BlindCaseHandleV4, HiddenCaseSpecV4, VALID_PREDICTION_KINDS_V4

MAX_IPC_MESSAGE_BYTES_V4 = 4_194_304  # Accommodates serialized full-state sequential model configs.
IPC_PROTOCOL_VERSION_V4 = "vcfe-ipc-4.0.0"
MAX_STDERR_BYTES_V4 = 65_536

OS_ISOLATION_METADATA_V4: dict[str, str] = {
    "protocol_version": IPC_PROTOCOL_VERSION_V4,
    "process_isolation": "SEPARATE_OS_PROCESS",
    "fresh_process_per_episode": "TRUE",
    "in_process_proxy_callbacks": "NONE_REMOVED",
    "capability_token_auth": "HMAC_SHA256_EPHEMERAL_CSPRNG_REQUIRED_ON_ALL_CMDS",
    "request_id_correlation": "MONOTONIC_UNIQUE_REQUIRED",
    "syscall_isolation": "NOT_AVAILABLE_SUBPROCESS_ONLY",
    "vm_or_gvisor": "FALSE",
}

_ALLOWED_ACT_KEYS_V4 = frozenset({"protocol_version", "req_id", "case_token", "cmd", "action"})
_ALLOWED_FINISH_KEYS_V4 = frozenset(
    {
        "protocol_version",
        "req_id",
        "case_token",
        "cmd",
        "predicted_causes",
        "prediction_kind",
        "abstained",
        "confidence",
        "hypothesis_probs",
        "posterior_used",
        "model_sha256",
        "unnecessary_post_y2_probes",
        "stop_reason",
    }
)

_FORBIDDEN_WIRE_KEYS_V4 = frozenset(
    {
        "ground_truth_causes",
        "twin_causes",
        "equivalence_class",
        "family",
        "category",
        "objective",
        "oracle",
        "seed",
        "case_ordinal",
        "_spec",
        "token_secret",
        "alias_state",
        "eval_secret",
    }
)


def _assert_no_forbidden_keys_v4(obj: Any, *, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_WIRE_KEYS_V4:
                raise ContractValidationError(f"Forbidden privileged key {ks!r} on IPC wire at {path}")
            _assert_no_forbidden_keys_v4(v, path=f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_forbidden_keys_v4(item, path=f"{path}[{i}]")


def _encode_line_v4(payload: Mapping[str, Any], *, max_bytes: int = MAX_IPC_MESSAGE_BYTES_V4) -> bytes:
    _assert_no_forbidden_keys_v4(payload)
    raw = (strict_canonical_json(dict(payload)) + "\n").encode("utf-8")
    if len(raw) > max_bytes:
        raise ContractValidationError(f"IPC frame size {len(raw)} exceeds limit {max_bytes}")
    return raw


def _decode_line_v4(line: bytes, *, max_bytes: int = MAX_IPC_MESSAGE_BYTES_V4) -> dict[str, Any]:
    if not line:
        raise ContractValidationError("Empty IPC frame")
    if len(line) > max_bytes:
        raise ContractValidationError(f"Incoming IPC frame size {len(line)} exceeds limit {max_bytes}")
    parsed = strict_json_loads(line.decode("utf-8"), max_bytes=max_bytes)
    if not isinstance(parsed, dict):
        raise ContractValidationError("IPC frame must be a JSON object")
    return parsed


class PrivilegedCaseAuthorityV4:
    """Trusted parent-process authority owning spec, handle, oracle, and opaque token mapping."""

    def __init__(self, spec: HiddenCaseSpecV4) -> None:
        self._spec = spec
        self._handle = BlindCaseHandleV4(spec)
        self._transcript: list[dict[str, Any]] = []
        self._finished = False
        self._seen_req_ids: set[int] = set()
        self._last_req_id: int = 0

    def initial_candidate_message(self) -> dict[str, Any]:
        base = self._handle.baseline_obs
        filtered = {k: base[k] for k in PUBLIC_BASELINE_FIELDS_V3}
        msg = {
            "protocol_version": IPC_PROTOCOL_VERSION_V4,
            "cmd": "init",
            "case_token": self._handle.case_token,
            "baseline_obs": filtered,
            "remaining_budget": int(self._handle.remaining_budget()),
            "allowed_interventions": list(self._handle.allowed_interventions),
        }
        _assert_no_forbidden_keys_v4(msg)
        return copy.deepcopy(msg)

    def _validate_envelope(self, req: Mapping[str, Any]) -> tuple[dict[str, Any] | None, int | None]:
        req_id = req.get("req_id")
        proto = req.get("protocol_version")
        tok = req.get("case_token")
        if proto != IPC_PROTOCOL_VERSION_V4:
            return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id if isinstance(req_id, int) and not isinstance(req_id, bool) else None, "ok": False, "error": "protocol_version_mismatch"}, None
        if isinstance(req_id, bool) or not isinstance(req_id, int) or req_id <= self._last_req_id or req_id in self._seen_req_ids:
            return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": None, "ok": False, "error": "invalid_or_replayed_req_id"}, None
        if not isinstance(tok, str) or not hmac.compare_digest(tok, self._handle.case_token):
            self._seen_req_ids.add(req_id)
            self._last_req_id = req_id
            return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "invalid_capability_token"}, None
        self._seen_req_ids.add(req_id)
        self._last_req_id = req_id
        return None, req_id

    def handle_candidate_request(self, req: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if not isinstance(req, Mapping):
            return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": None, "ok": False, "error": "malformed_request"}, None
        if self._finished:
            return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": None, "ok": False, "error": "session_closed"}, None

        env_err, req_id = self._validate_envelope(req)
        if env_err is not None:
            return env_err, None
        assert req_id is not None

        cmd = req.get("cmd")
        if cmd == "act":
            if set(req.keys()) != _ALLOWED_ACT_KEYS_V4:
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "malformed_request"}, None
            action = req.get("action")
            if not isinstance(action, str) or not action:
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "malformed_request"}, None
            if action not in self._handle.allowed_interventions:
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "disallowed_action"}, None
            if self._handle.remaining_budget() <= 0:
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "budget_exhausted"}, None
            obs = self._handle.execute_intervention(action)
            filtered = {k: obs[k] for k in PUBLIC_INTERVENTION_FIELDS_V3}
            self._transcript.append({"action": action, "observation": copy.deepcopy(filtered)})
            reply = {
                "protocol_version": IPC_PROTOCOL_VERSION_V4,
                "req_id": req_id,
                "ok": True,
                "observation": filtered,
                "remaining_budget": int(self._handle.remaining_budget()),
            }
            _assert_no_forbidden_keys_v4(reply)
            return reply, None

        if cmd == "finish":
            if not set(req.keys()).issubset(_ALLOWED_FINISH_KEYS_V4):
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "malformed_request"}, None
            preds = req.get("predicted_causes")
            pkind = req.get("prediction_kind")
            abstained = req.get("abstained")
            conf = req.get("confidence")
            if (
                not isinstance(preds, list)
                or not all(isinstance(x, str) for x in preds)
                or pkind not in VALID_PREDICTION_KINDS_V4
                or not isinstance(abstained, bool)
                or isinstance(conf, bool)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
            ):
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "malformed_request"}, None
            if (pkind == "abstain") != abstained:
                return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "malformed_request"}, None
            self._finished = True
            return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": True, "accepted": True}, copy.deepcopy(dict(req))

        return {"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": req_id, "ok": False, "error": "unknown_command"}, None

    def transcript(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._transcript)

    def privileged_spec_for_oracle(self) -> HiddenCaseSpecV4:
        """Strictly parent-side scoring/evaluation accessor (never sent across IPC)."""
        return self._spec


@dataclass(frozen=True)
class IpcEpisodeResultV4:
    """Parent-recorded outcome of one isolated subprocess candidate episode."""

    case_token: str
    strategy: str
    predicted_causes: tuple[str, ...]
    prediction_kind: str  # exact | healthy | ambiguous_class | abstain
    abstained: bool
    posterior_used: bool
    model_sha256: str | None
    hypothesis_probs: dict[str, float] | None
    confidence: float
    transcript: tuple[dict[str, Any], ...]
    total_probe_cost: float
    unnecessary_post_y2_probes: int
    wall_seconds: float
    worker_exit_code: int
    malformed_requests_rejected: int
    ipc_messages_sent: int
    ipc_messages_received: int
    stop_reason: str


def run_candidate_episode_ipc(
    authority: PrivilegedCaseAuthorityV4,
    *,
    strategy: str,
    strategy_config: Mapping[str, Any] | None = None,
    worker_module: str = "amde.aim_ultra.vcfe_v3._worker_v4",
    extra_pythonpath: str | None = None,
    extra_env_deny: Sequence[str] = (),
    timeout_s: float = 30.0,
) -> IpcEpisodeResultV4:
    """Execute ANY untrusted candidate strategy inside a fresh isolated OS subprocess."""
    t0 = time.perf_counter()
    src_root = str(Path(__file__).resolve().parents[3])
    clean_env = scrub_environment(dict(os.environ))
    for k in extra_env_deny:
        clean_env.pop(k, None)
    clean_env["PYTHONPATH"] = os.pathsep.join([extra_pythonpath, src_root]) if extra_pythonpath else src_root
    clean_env["PYTHONUTF8"] = "1"
    clean_env["PYTHONIOENCODING"] = "utf-8"
    clean_env["CUDA_VISIBLE_DEVICES"] = ""
    for tv in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        clean_env[tv] = "1"

    sent = 0
    received = 0
    rejected = 0
    submission: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="vcfe4_iso_") as tmp_cwd:
        proc = subprocess.Popen(
            [sys.executable, "-m", worker_module],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=tmp_cwd,
            env=clean_env,
            shell=False,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        stderr_buf: list[bytes] = []

        def _drain() -> None:
            kept = 0
            try:
                while True:
                    chunk = proc.stderr.read(8192)
                    if not chunk:
                        break
                    if kept < MAX_STDERR_BYTES_V4:
                        keep = chunk[: MAX_STDERR_BYTES_V4 - kept]
                        stderr_buf.append(keep)
                        kept += len(keep)
            except Exception:
                pass

        t_err = threading.Thread(target=_drain, daemon=True)
        t_err.start()
        timed_out = [False]

        def _on_timeout() -> None:
            timed_out[0] = True
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass

        watchdog = threading.Timer(timeout_s, _on_timeout)
        watchdog.daemon = True
        watchdog.start()
        try:
            init_msg = authority.initial_candidate_message()
            cfg = {"strategy": strategy}
            if strategy_config:
                _assert_no_forbidden_keys_v4(strategy_config)
                cfg.update(dict(strategy_config))
            init_msg["strategy_config"] = cfg
            proc.stdin.write(_encode_line_v4(init_msg))
            proc.stdin.flush()
            sent += 1

            for _ in range(32):
                line = proc.stdout.readline(MAX_IPC_MESSAGE_BYTES_V4 + 64)
                if timed_out[0]:
                    raise TimeoutError(f"Isolated v4 worker timed out after {timeout_s}s for strategy={strategy!r}")
                if not line:
                    break
                received += 1
                try:
                    req = _decode_line_v4(line)
                except ContractValidationError:
                    rejected += 1
                    proc.stdin.write(_encode_line_v4({"protocol_version": IPC_PROTOCOL_VERSION_V4, "req_id": None, "ok": False, "error": "malformed_request"}))
                    proc.stdin.flush()
                    sent += 1
                    continue

                reply, final_sub = authority.handle_candidate_request(req)
                if not reply.get("ok", False):
                    rejected += 1
                proc.stdin.write(_encode_line_v4(reply))
                proc.stdin.flush()
                sent += 1
                if final_sub is not None:
                    submission = final_sub
                    break

            try:
                proc.stdin.close()
            except Exception:
                pass
            rc = proc.wait(timeout=max(0.1, (t0 + timeout_s) - time.perf_counter()))
            if timed_out[0]:
                raise TimeoutError(f"Isolated v4 worker timed out after {timeout_s}s for strategy={strategy!r}")
        except subprocess.TimeoutExpired:
            timed_out[0] = True
            proc.kill()
            proc.wait(timeout=5)
            raise TimeoutError(f"Isolated v4 worker timed out after {timeout_s}s for strategy={strategy!r}")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if pipe and not pipe.closed:
                        pipe.close()
                except Exception:
                    pass
            t_err.join(timeout=2)

        if rc != 0:
            err_txt = b"".join(stderr_buf).decode("utf-8", errors="replace")[:600]
            raise RuntimeError(f"Isolated v4 worker exited non-zero (rc={rc}): {err_txt}")
        if submission is None:
            err_txt = b"".join(stderr_buf).decode("utf-8", errors="replace")[:600]
            raise RuntimeError(f"Isolated v4 worker exited without finish (rc={rc}): {err_txt}")

    # Recompute cost & unnecessary post-y2 probes STRICTLY in the trusted parent from its own transcript!
    transcript = authority.transcript()
    tot_cost = 0.0
    saw_y2 = False
    unnec = 0
    for rec in transcript:
        if saw_y2:
            unnec += 1
        obs = rec["observation"]
        tot_cost += float(obs["cost"])
        if bool(obs["incremental_positive"]) and bool(obs["reached_target"]):
            saw_y2 = True

    hp_raw = submission.get("hypothesis_probs")
    hp = {str(k): round(float(v), 6) for k, v in hp_raw.items()} if isinstance(hp_raw, dict) else None
    return IpcEpisodeResultV4(
        case_token=authority.initial_candidate_message()["case_token"],
        strategy=strategy,
        predicted_causes=tuple(sorted(submission["predicted_causes"]))
        if submission["prediction_kind"] in ("exact", "ambiguous_class")
        else tuple(submission["predicted_causes"]),
        prediction_kind=str(submission["prediction_kind"]),
        abstained=bool(submission["abstained"]),
        posterior_used=bool(submission.get("posterior_used", False)),
        model_sha256=(str(submission["model_sha256"]) if submission.get("model_sha256") else None),
        hypothesis_probs=hp,
        confidence=round(float(max(0.0, min(1.0, submission["confidence"]))), 6),
        transcript=tuple(transcript),
        total_probe_cost=round(tot_cost, 4),
        unnecessary_post_y2_probes=unnec,
        wall_seconds=round(max(0.0, time.perf_counter() - t0), 6),
        worker_exit_code=int(rc),
        malformed_requests_rejected=rejected,
        ipc_messages_sent=sent,
        ipc_messages_received=received,
        stop_reason=str(submission.get("stop_reason", "")),
    )
