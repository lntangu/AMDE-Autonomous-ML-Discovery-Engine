"""WP-002 Tests: Image security guards, CLI categorical flags, hard subprocess timeout, and 4D isolated replay."""

from __future__ import annotations

import ast
import csv
import json
import os
import sys
import time
from pathlib import Path

import pytest
from tests._symlink_support import require_symlink
from sklearn.datasets import load_iris

from amde_v75.core import ValidationError
from amde_v8.cli import main as cli_main
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine, _run_subprocess_process_group_hard_timeout
from amde_v8.modalities.image_2d import load_image_rgb_safe
from amde_v8.modalities.optional_providers import load_image_pil_features
from amde_v8.modalities.spatiotemporal_4d import classify_spatiotemporal_4d, verify_4d_replay_isolated
from amde_v8.replay_contract import VerificationReceipt


def _capture(capsys, argv: list[str]) -> tuple[int, dict]:
    rc = cli_main(argv)
    out = capsys.readouterr().out
    return rc, json.loads(out)


def _synth_4d_volume(t_len: int, d: int, h: int, w: int, base: float, slope: float, *, hotspot: bool = False):
    vols = []
    for t in range(t_len):
        cube = []
        for z in range(d):
            plane = []
            for y in range(h):
                row = []
                for x in range(w):
                    bump = 5.0 if (hotspot and z == d // 2 and y == h // 2 and x == w // 2) else 0.0
                    row.append(round(base + slope * t + 0.1 * (x + y + z) + bump, 4))
                plane.append(row)
            cube.append(plane)
        vols.append(cube)
    return vols


def test_image_safe_loader_allowlist_symlink_and_bomb_guard(tmp_path: Path) -> None:
    Image = pytest.importorskip("PIL.Image")
    # Allowed formats succeed (PNG, JPEG, WEBP, BMP) via both load_image_rgb_safe and load_image_pil_features.
    img = Image.new("RGB", (8, 6), color=(120, 40, 200))
    for ext, fmt in (("png", "PNG"), ("jpg", "JPEG"), ("webp", "WEBP"), ("bmp", "BMP")):
        p = tmp_path / f"ok.{ext}"
        img.save(p, format=fmt)
        grid = load_image_rgb_safe(p)
        assert len(grid) == 6 and len(grid[0]) == 8 and len(grid[0][0]) == 3
        res = load_image_pil_features(p, resize=(4, 4))
        assert res.modality == "image_2d" and res.feature_dim > 0

    # TIFF, EPS, and PDF bytes rejected even when disguised with .png extension.
    tiff_p = tmp_path / "bad.tiff"
    img.save(tiff_p, format="TIFF")
    tiff_disguised = tmp_path / "disguised_tiff.png"
    tiff_disguised.write_bytes(tiff_p.read_bytes())

    eps_p = tmp_path / "bad.eps"
    eps_p.write_bytes(b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n")
    pdf_p = tmp_path / "bad.pdf"
    pdf_p.write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n")

    for bad_path in (tiff_p, tiff_disguised, eps_p, pdf_p):
        with pytest.raises(ValidationError):
            load_image_rgb_safe(bad_path)
        with pytest.raises(ValidationError):
            load_image_pil_features(bad_path)

    # Disallowed format allowlist argument rejected.
    with pytest.raises(ValidationError):
        load_image_rgb_safe(tmp_path / "ok.png", allowed_formats=("TIFF",))

    # Pixel-bomb cap enforced before decode.
    with pytest.raises(ValidationError, match="max_pixels"):
        load_image_rgb_safe(tmp_path / "ok.png", max_pixels=16)
    with pytest.raises(ValidationError, match="max_pixels"):
        load_image_pil_features(tmp_path / "ok.png", max_pixels=16)

    # Static AST audit: zero ImageMath or ImageCms imports/references in image_2d.py or optional_providers.py.
    for mod_path in (
        Path(__file__).resolve().parents[1] / "src/amde_v8/modalities/image_2d.py",
        Path(__file__).resolve().parents[1] / "src/amde_v8/modalities/optional_providers.py",
    ):
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "PIL" in node.module:
                for alias in node.names:
                    assert alias.name not in ("ImageMath", "ImageCms")
            if isinstance(node, ast.Attribute):
                assert node.attr not in ("ImageMath", "ImageCms")


def test_image_safe_loader_rejects_symlink(tmp_path: Path) -> None:
    Image = pytest.importorskip("PIL.Image")
    require_symlink("image safe loader symlink rejection")
    ok_p = tmp_path / "ok.png"
    Image.new("RGB", (8, 6), color=(120, 40, 200)).save(ok_p, format="PNG")
    sym_p = tmp_path / "link.png"
    sym_p.symlink_to(ok_p)
    with pytest.raises(ValidationError, match="[Ss]ymlink"):
        load_image_rgb_safe(sym_p)
    with pytest.raises(ValidationError, match="[Ss]ymlink"):
        load_image_pil_features(sym_p)


def test_cli_categorical_flags_validation_and_e2e(tmp_path: Path, capsys) -> None:
    Xi, yi = load_iris(return_X_y=True)
    X0, X1 = Xi[yi == 0][:20], Xi[yi == 1][:20]
    clf_csv = tmp_path / "cat_iris.csv"
    with clf_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cat_nom", "cat_ord", "f2", "f3", "label"])
        for idx, (r0, r1) in enumerate(zip(X0, X1, strict=True)):
            w.writerow([idx % 3, idx % 2, r0[2], r0[3], 0])
            w.writerow([(idx + 1) % 3, (idx + 1) % 2, r1[2], r1[3], 1])

    # Pipeline engine cleanly rejects adaptive-only categorical flags.
    for flag, val in (("--categorical-indices", "0"), ("--categorical-kinds", "0:nominal")):
        rc_p, err_p = _capture(
            capsys,
            [
                "discover",
                "--csv",
                str(clf_csv),
                "--target",
                "label",
                "--task",
                "classification",
                "--engine",
                "pipeline",
                "--out",
                str(tmp_path / f"ws_pipe_{flag.strip('-')}"),
                flag,
                val,
            ],
        )
        assert rc_p == 2 and err_p["error"] == "ValidationError"

    # Malformed categorical flags rejected cleanly.
    bad_specs = [
        ("--categorical-indices", "True"),
        ("--categorical-indices", "-1"),
        ("--categorical-indices", "0,0"),
        ("--categorical-indices", "0,,1"),
        ("--categorical-indices", "1.5"),
        ("--categorical-kinds", "0:unknown"),
        ("--categorical-kinds", "0nominal"),
        ("--categorical-kinds", "0:nominal,0:ordinal"),
        ("--categorical-kinds", "True:nominal"),
    ]
    for i, (flag, val) in enumerate(bad_specs):
        rc_b, err_b = _capture(
            capsys,
            [
                "discover",
                "--csv",
                str(clf_csv),
                "--target",
                "label",
                "--task",
                "classification",
                "--engine",
                "adaptive",
                "--out",
                str(tmp_path / f"ws_bad_{i}"),
                flag,
                val,
            ],
        )
        assert rc_b == 2 and err_b["error"] == "ValidationError", (flag, val, rc_b, err_b)

    # Valid adaptive CLI run passes end-to-end.
    rc_ok, rep_ok = _capture(
        capsys,
        [
            "discover",
            "--csv",
            str(clf_csv),
            "--target",
            "label",
            "--task",
            "classification",
            "--engine",
            "adaptive",
            "--categorical-indices",
            "0",
            "--categorical-kinds",
            "0:nominal,1:ordinal",
            "--out",
            str(tmp_path / "ws_ok"),
        ],
    )
    assert rc_ok == 0 and rep_ok["verification_status"] == "VERIFIED"


def test_hard_timeout_subprocess_enforcement_and_kill(tmp_path: Path) -> None:
    import numpy as np

    Xi, yi = load_iris(return_X_y=True)
    X_sub = np.vstack([Xi[yi == 0][:20], Xi[yi == 1][:20]])
    y_sub = np.concatenate([yi[yi == 0][:20], yi[yi == 1][:20]])

    # Default remains cooperative in-process checks.
    eng_coop = AdaptiveDiscoveryEngine(tmp_path / "ws_coop")
    rep_coop = eng_coop.discover_tabular(X_sub, y_sub, task="classification", time_budget_s=10.0)
    assert rep_coop.resource_report["timeout_enforcement"] == "COOPERATIVE_BOUNDARY_CHECKS"

    # Opt-in subprocess hard timeout succeeds and records honest label.
    eng_hard = AdaptiveDiscoveryEngine(tmp_path / "ws_hard")
    rep_hard = eng_hard.discover_tabular(
        X_sub,
        y_sub,
        task="classification",
        time_budget_s=20.0,
        hard_timeout_subprocess=True,
    )
    import signal

    has_setsid = hasattr(os, "setsid") and hasattr(os, "killpg") and hasattr(signal, "SIGTERM")
    assert rep_hard.verification_status == "VERIFIED"
    if not has_setsid:
        assert rep_hard.resource_report["timeout_enforcement"] == "COOPERATIVE_BOUNDARY_CHECKS"
        pytest.skip("OS lacks setsid/killpg; cooperative fallback label verified")
    assert rep_hard.resource_report["timeout_enforcement"] == "SUBPROCESS_PROCESS_GROUP_HARD_KILL"

    # Blocking child that ignores SIGTERM MUST be killed via SIGKILL promptly with zero orphan PID left.
    pid_file = tmp_path / "child_pid.txt"
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        _run_subprocess_process_group_hard_timeout(
            [
                sys.executable,
                "-c",
                f"import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)",
            ],
            timeout_s=0.5,
            grace_s=0.15,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0
    assert pid_file.exists(), "Child never started before timeout"
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    alive = True
    for _ in range(10):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert not alive, f"Child PID {child_pid} still alive after hard timeout kill!"

    # Also confirm discover_tabular itself raises TimeoutError promptly on tight hard deadline.
    t1 = time.monotonic()
    with pytest.raises(TimeoutError):
        AdaptiveDiscoveryEngine(tmp_path / "ws_timeout").discover_tabular(
            X_sub,
            y_sub,
            task="classification",
            time_budget_s=0.05,
            hard_timeout_subprocess=True,
        )
    assert (time.monotonic() - t1) < 3.0


def test_spatiotemporal_4d_isolated_replay_truthfulness(tmp_path: Path) -> None:
    tr_v = [
        _synth_4d_volume(6, 3, 3, 3, 1.0, 0.5) for _ in range(5)
    ] + [
        _synth_4d_volume(6, 3, 3, 3, 4.0, -0.5, hotspot=True) for _ in range(5)
    ]
    tr_y = [0] * 5 + [1] * 5
    te_v = [_synth_4d_volume(6, 3, 3, 3, 1.1, 0.45), _synth_4d_volume(6, 3, 3, 3, 4.2, -0.45, hotspot=True)]
    te_y = [0, 1]

    ws = tmp_path / "ws4d"
    res = classify_spatiotemporal_4d(tr_v, tr_y, te_v, test_labels=te_y, model="logreg", workspace_dir=ws)
    assert res.metrics["isolated_replay"] is False
    assert res.verified_independently is False

    spec_p = next(ws.glob("st4d_spec_*.json"))
    rcpt_p = next(ws.glob("st4d_receipt_*.json"))
    payload_p = next(ws.glob("st4d_payload_*.json"))

    # Fresh subprocess replay verifies digests + refit metric parity -> isolated_replay=True!
    iso = verify_4d_replay_isolated(spec_p, rcpt_p)
    assert iso["verified"] is True
    assert iso["isolated_replay"] is True
    assert iso["subprocess_pid"] != os.getpid()
    assert iso["input_digest_matched"] is True
    assert iso["candidate_digest_matched"] is True
    iso_rcpt = VerificationReceipt.from_dict(iso["receipt"])
    assert iso_rcpt.verify_integrity(require_isolated=True) == (True, "ok")

    # Missing raw payload MUST stay honest (isolated_replay=False, verified=False).
    ws_no_payload = tmp_path / "ws4d_nopayload"
    ws_no_payload.mkdir()
    sp2 = ws_no_payload / spec_p.name
    rp2 = ws_no_payload / rcpt_p.name
    sp2.write_bytes(spec_p.read_bytes())
    rp2.write_bytes(rcpt_p.read_bytes())
    iso_missing = verify_4d_replay_isolated(sp2, rp2)
    assert iso_missing["verified"] is False
    assert iso_missing["isolated_replay"] is False
    assert iso_missing["integrity_ok"] is True

    # Tampered payload fails digest check -> verified=False, isolated_replay=False.
    tampered_doc = json.loads(payload_p.read_text(encoding="utf-8"))
    tampered_doc["train_volumes"][0][0][0][0][0] += 999.0
    tampered_p = tmp_path / "tampered_payload.json"
    tampered_p.write_text(json.dumps(tampered_doc), encoding="utf-8")
    iso_tamp = verify_4d_replay_isolated(spec_p, rcpt_p, payload_path=tampered_p)
    assert iso_tamp["verified"] is False
    assert iso_tamp["isolated_replay"] is False
    assert iso_tamp["input_digest_matched"] is False


def test_spatiotemporal_4d_isolated_replay_rejects_symlink(tmp_path: Path) -> None:
    require_symlink("verify_4d_replay_isolated symlink rejection")
    tr_v = [
        _synth_4d_volume(6, 3, 3, 3, 1.0, 0.5) for _ in range(5)
    ] + [
        _synth_4d_volume(6, 3, 3, 3, 4.0, -0.5, hotspot=True) for _ in range(5)
    ]
    tr_y = [0] * 5 + [1] * 5
    te_v = [_synth_4d_volume(6, 3, 3, 3, 1.1, 0.45), _synth_4d_volume(6, 3, 3, 3, 4.2, -0.45, hotspot=True)]
    ws = tmp_path / "ws4d"
    classify_spatiotemporal_4d(tr_v, tr_y, te_v, test_labels=[0, 1], model="logreg", workspace_dir=ws)
    spec_p = next(ws.glob("st4d_spec_*.json"))
    rcpt_p = next(ws.glob("st4d_receipt_*.json"))
    sym_sp = tmp_path / "sym_spec.json"
    sym_sp.symlink_to(spec_p)
    with pytest.raises(ValidationError, match="[Ss]ymlink"):
        verify_4d_replay_isolated(sym_sp, rcpt_p)
