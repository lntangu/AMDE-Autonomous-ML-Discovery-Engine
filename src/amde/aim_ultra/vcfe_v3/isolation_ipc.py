"""FIX-004 — Privileged-state isolation via separate authority, thin proxy, and subprocess IPC.

Security model (honest scope):
- `PrivilegedCaseAuthority` lives strictly in the parent process and owns `HiddenCaseSpecV3`,
  ground truth, twin identity, mechanism family, category, objective, and oracle scoring.
- `CandidateSessionProxy` contains ZERO references to `HiddenCaseSpecV3` or `BlindCaseHandleV3`
  (callbacks + immutable data copies only).
- `run_candidate_subprocess()` runs candidate code in a **separate OS process** with:
    - scrubbed environment (`scrub_environment()`, strips secrets/tokens/cloud keys)
    - isolated empty temporary working directory (`cwd=tmp_dir`)
    - explicit `PYTHONPATH` pointing ONLY to `src/` (no evaluator temp paths)
    - strict RFC 8259 JSON-lines protocol (`max_message_bytes=262144`, `shell=False`)
    - allowlisted command schema rejecting extra keys, NaN/Inf, malformed actions, and post-budget calls.
- Honest boundary note: this establishes real **separate-process memory & IPC isolation**
  against Python introspection (`self._spec`, `gc.get_objects()`, parent frames, imported
  modules, env secrets, cross-case state). It does NOT claim VM/gVisor syscall isolation
  against hostile native C/OS exploits on bare Windows.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Mapping

from ..contracts import (
    ContractValidationError,
    strict_canonical_json,
    strict_json_loads,
)
from ..resource_v2 import scrub_environment
from .benchmark import (
    BlindCaseHandleV3,
    HiddenCaseSpecV3,
    PUBLIC_BASELINE_FIELDS_V3,
    PUBLIC_INTERVENTION_FIELDS_V3,
)

MAX_IPC_MESSAGE_BYTES = 262_144
_ALLOWED_FINISH_KEYS = frozenset(
    {
        "cmd",
        "predicted_causes",
        "abstained",
        "confidence",
        "hypothesis_probs",
        "posterior_used",
        "calibrated_model_sha256",
        "unnecessary_post_y2_probes",
        "stop_reason",
    }
)
_FORBIDDEN_WIRE_KEYS = frozenset(
    {
        "ground_truth_causes",
        "twin_causes",
        "family",
        "category",
        "objective",
        "oracle",
        "seed",
        "_spec",
        "alias_state",
        "eval_secret",
    }
)


def _assert_no_forbidden_keys(obj: Any, *, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            ks = str(k)
            if ks in _FORBIDDEN_WIRE_KEYS:
                raise ContractValidationError(f"Forbidden privileged key {ks!r} attempted on IPC wire at {path}")
            _assert_no_forbidden_keys(v, path=f"{path}.{ks}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_no_forbidden_keys(item, path=f"{path}[{i}]")


def _encode_ipc_line(payload: Mapping[str, Any], *, max_bytes: int = MAX_IPC_MESSAGE_BYTES) -> bytes:
    _assert_no_forbidden_keys(payload)
    raw = (strict_canonical_json(dict(payload)) + "\n").encode("utf-8")
    if len(raw) > max_bytes:
        raise ContractValidationError(f"IPC message size {len(raw)} exceeds limit {max_bytes}")
    return raw


def _decode_ipc_line(line: bytes, *, max_bytes: int = MAX_IPC_MESSAGE_BYTES) -> dict[str, Any]:
    if not line:
        raise ContractValidationError("Empty IPC frame")
    if len(line) > max_bytes:
        raise ContractValidationError(f"Incoming IPC frame size {len(line)} exceeds limit {max_bytes}")
    parsed = strict_json_loads(line.decode("utf-8"), max_bytes=max_bytes)
    if not isinstance(parsed, dict):
        raise ContractValidationError("IPC frame must be a JSON object")
    return parsed


class PrivilegedCaseAuthority:
    """Parent-side trusted authority owning HiddenCaseSpecV3, handle, and scoring."""

    def __init__(self, spec: HiddenCaseSpecV3) -> None:
        self._spec = spec
        self._handle = BlindCaseHandleV3(spec)
        self._transcript: list[dict[str, Any]] = []
        self._finished = False

    def initial_candidate_message(self) -> dict[str, Any]:
        """Serialize ONLY the documented public initial state (zero privileged fields)."""
        base = self._handle.baseline_obs
        filtered = {k: base[k] for k in PUBLIC_BASELINE_FIELDS_V3}
        msg = {
            "cmd": "init",
            "case_token": self._handle.case_token,
            "baseline_obs": filtered,
            "remaining_budget": int(self._handle.remaining_budget()),
            "allowed_interventions": list(self._handle.allowed_interventions),
        }
        _assert_no_forbidden_keys(msg)
        return copy.deepcopy(msg)

    def handle_candidate_request(self, req: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Validate one candidate IPC message. Returns `(reply_dict, final_submission_or_None)`."""
        if not isinstance(req, Mapping):
            return {"ok": False, "error": "malformed_request"}, None
        if self._finished:
            return {"ok": False, "error": "session_closed"}, None

        cmd = req.get("cmd")
        if cmd == "act":
            if set(req.keys()) != {"cmd", "action"}:
                return {"ok": False, "error": "malformed_request"}, None
            action = req.get("action")
            if not isinstance(action, str) or not action:
                return {"ok": False, "error": "malformed_request"}, None
            if action not in self._handle.allowed_interventions:
                # Label-free error code — never echoes family, category, or ground truth!
                return {"ok": False, "error": "disallowed_action"}, None
            if self._handle.remaining_budget() <= 0:
                return {"ok": False, "error": "budget_exhausted"}, None
            obs = self._handle.execute_intervention(action)
            filtered = {k: obs[k] for k in PUBLIC_INTERVENTION_FIELDS_V3}
            self._transcript.append({"action": action, "observation": copy.deepcopy(filtered)})
            reply = {
                "ok": True,
                "observation": filtered,
                "remaining_budget": int(self._handle.remaining_budget()),
            }
            _assert_no_forbidden_keys(reply)
            return reply, None

        if cmd == "finish":
            if not set(req.keys()).issubset(_ALLOWED_FINISH_KEYS):
                return {"ok": False, "error": "malformed_request"}, None
            preds = req.get("predicted_causes")
            abstained = req.get("abstained")
            conf = req.get("confidence")
            if (
                not isinstance(preds, list)
                or not all(isinstance(x, str) for x in preds)
                or not isinstance(abstained, bool)
                or isinstance(conf, bool)
                or not isinstance(conf, (int, float))
            ):
                return {"ok": False, "error": "malformed_request"}, None
            self._finished = True
            return {"ok": True, "accepted": True}, copy.deepcopy(dict(req))

        return {"ok": False, "error": "unknown_command"}, None

    def transcript(self) -> list[dict[str, Any]]:
        """Privileged parent-only action/observation transcript."""
        return copy.deepcopy(self._transcript)

    def privileged_spec_for_oracle(self) -> HiddenCaseSpecV3:
        """Trusted scoring-only accessor (never sent over IPC or passed to candidates)."""
        return self._spec


class CandidateSessionProxy:
    """Thin zero-privilege candidate view containing NO reference to HiddenCaseSpecV3."""

    def __init__(
        self,
        *,
        case_token: str,
        baseline_obs: Mapping[str, Any],
        allowed_interventions: tuple[str, ...],
        remaining_budget_fn: Callable[[], int],
        execute_fn: Callable[[str], dict[str, Any]],
    ) -> None:
        self._case_token = str(case_token)
        self._baseline = copy.deepcopy(dict(baseline_obs))
        self._allowed = tuple(allowed_interventions)
        self._rem_fn = remaining_budget_fn
        self._exec_fn = execute_fn

    @property
    def case_token(self) -> str:
        return self._case_token

    @property
    def baseline_obs(self) -> dict[str, Any]:
        return copy.deepcopy(self._baseline)

    @property
    def allowed_interventions(self) -> tuple[str, ...]:
        return self._allowed

    def remaining_budget(self) -> int:
        return int(self._rem_fn())

    def execute_intervention(self, action: str) -> dict[str, Any]:
        return copy.deepcopy(self._exec_fn(action))


@dataclass(frozen=True)
class SubprocessSessionResult:
    submission: dict[str, Any]
    transcript: list[dict[str, Any]]
    ipc_messages_sent: int
    ipc_messages_received: int
    worker_exit_code: int
    malformed_requests_rejected: int


def run_candidate_subprocess(
    authority: PrivilegedCaseAuthority,
    *,
    worker_module: str = "amde.aim_ultra.vcfe_v3._candidate_worker",
    worker_mode_payload: Mapping[str, Any] | None = None,
    extra_env_deny: Mapping[str, str] | None = None,
    timeout_s: float = 30.0,
) -> SubprocessSessionResult:
    """Execute one candidate episode inside an isolated subprocess over strict JSON-lines IPC."""
    src_root = str(Path(__file__).resolve().parents[3])
    clean_env = scrub_environment(dict(os.environ))
    # Guarantee no evaluator secret sentinel ever leaks even if caller set it on parent env.
    if extra_env_deny:
        for k in extra_env_deny:
            clean_env.pop(k, None)
    clean_env["PYTHONPATH"] = src_root
    clean_env["PYTHONUTF8"] = "1"
    clean_env["PYTHONIOENCODING"] = "utf-8"

    sent = 0
    received = 0
    rejected = 0
    submission: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="vcfe3_iso_") as tmp_cwd:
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

        def _drain_stderr() -> None:
            try:
                data = proc.stderr.read(65536)
                if data:
                    stderr_buf.append(data)
            except (OSError, ValueError):
                pass
            except Exception as exc:
                logging.getLogger(__name__).warning("Unexpected error draining candidate stderr: %s", exc)

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_err.start()

        try:
            init_msg = authority.initial_candidate_message()
            if worker_mode_payload:
                _assert_no_forbidden_keys(worker_mode_payload)
                init_msg["worker_config"] = dict(worker_mode_payload)
            proc.stdin.write(_encode_ipc_line(init_msg))
            proc.stdin.flush()
            sent += 1

            max_turns = 64  # Hard cap prevents runaway malformed-request flooding.
            for _ in range(max_turns):
                line = proc.stdout.readline(MAX_IPC_MESSAGE_BYTES + 64)
                if not line:
                    break
                received += 1
                try:
                    req = _decode_ipc_line(line)
                except ContractValidationError:
                    rejected += 1
                    proc.stdin.write(_encode_ipc_line({"ok": False, "error": "malformed_request"}))
                    proc.stdin.flush()
                    sent += 1
                    continue

                reply, final_sub = authority.handle_candidate_request(req)
                if not reply.get("ok", False):
                    rejected += 1
                proc.stdin.write(_encode_ipc_line(reply))
                proc.stdin.flush()
                sent += 1
                if final_sub is not None:
                    submission = final_sub
                    break

            proc.stdin.close()
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            raise TimeoutError(f"Isolated candidate worker timed out after {timeout_s}s")
        finally:
            t_err.join(timeout=2)

        if submission is None:
            err_txt = b"".join(stderr_buf).decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Candidate worker exited without finish (rc={rc}): {err_txt}")

    return SubprocessSessionResult(
        submission=submission,
        transcript=authority.transcript(),
        ipc_messages_sent=sent,
        ipc_messages_received=received,
        worker_exit_code=int(rc),
        malformed_requests_rejected=rejected,
    )
