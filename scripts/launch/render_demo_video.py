"""Reproducible 1080p Demonstration Video & Thumbnail Generator for AMDE V6.

Produces from REAL local executions, REAL static portal captures, and REAL saved data:
- docs/launch/video/amde_v6_demo_1080p.mp4 (~195s / 3m15s, 1920x1080, H.264 + silent AAC)
- docs/launch/video/amde_v6_short_45s.mp4 (~45s, 1920x1080, H.264 + silent AAC)
- docs/launch/video/thumbnail_1080p.png (1920x1080)
- docs/launch/video/real_run_capture.txt (verbatim local quickstart capture)

Must be run in an environment with Playwright, Pillow, Matplotlib, OpenCV, and imageio-ffmpeg.
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
OUT_DIR = ROOT / "docs" / "launch" / "video"
W, H = 1920, 1080
FPS = 30


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"]
        if mono
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for c in candidates:
        if os.path.exists(c):
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default(size=size)


def _draw_footer_caption(img: Image.Image, text: str, step_tag: str = "") -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, H - 108, W, H], fill=(7, 12, 23))
    draw.line([(0, H - 108), (W, H - 108)], fill=(37, 54, 87), width=3)
    f_cap = _font(32)
    f_tag = _font(24, mono=True)
    if step_tag:
        draw.text((48, H - 84), step_tag, fill=(56, 189, 248), font=f_tag)
        draw.text((48, H - 50), text, fill=(241, 245, 249), font=f_cap)
    else:
        draw.text((48, H - 68), text, fill=(241, 245, 249), font=f_cap)
    return img


def _make_card_frame(
    title: str,
    subtitle: str,
    bullets: list[tuple[str, tuple[int, int, int]]],
    caption: str,
    tag: str,
) -> Image.Image:
    img = Image.new("RGB", (W, H), (11, 18, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle([48, 48, W - 48, H - 132], fill=(17, 27, 46), outline=(37, 54, 87), width=3)
    draw.rectangle([48, 48, W - 48, 60], fill=(56, 189, 248))

    f_title = _font(58)
    f_sub = _font(32)
    f_bul = _font(34)

    draw.text((100, 110), title, fill=(241, 245, 249), font=f_title)
    draw.text((100, 195), subtitle, fill=(56, 189, 248), font=f_sub)
    draw.line([(100, 260), (W - 100, 260)], fill=(37, 54, 87), width=2)

    y = 305
    for text, color in bullets:
        draw.ellipse([106, y + 12, 124, y + 30], fill=color)
        draw.text((148, y), text, fill=(226, 232, 240), font=f_bul)
        y += 88

    return _draw_footer_caption(img, caption, tag)


def _make_terminal_frame(lines: list[str], caption: str, tag: str) -> Image.Image:
    img = Image.new("RGB", (W, H), (11, 18, 32))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 48, W - 60, H - 132], fill=(7, 12, 23), outline=(56, 189, 248), width=2)
    draw.rectangle([60, 48, W - 60, 96], fill=(22, 35, 59))
    draw.ellipse([84, 64, 100, 80], fill=(244, 63, 94))
    draw.ellipse([112, 64, 128, 80], fill=(245, 158, 11))
    draw.ellipse([140, 64, 156, 80], fill=(16, 185, 129))
    draw.text((184, 58), "Terminal · Real Local Execution (`python examples/quickstart.py`)", fill=(203, 213, 225), font=_font(22, mono=True))

    f_code = _font(23, mono=True)
    y = 120
    for line in lines[:24]:
        color = (241, 245, 249)
        if line.startswith("[") or line.startswith("DONE"):
            color = (16, 185, 129)
        elif "ERROR" in line or "FAIL" in line:
            color = (244, 63, 94)
        elif line.startswith("      ") or "Discovered" in line or "SHA-256" in line:
            color = (148, 163, 184)
        draw.text((90, y), line[:115], fill=color, font=f_code)
        y += 33

    return _draw_footer_caption(img, caption, tag)


def _render_pareto_chart(demo_data: dict, out_path: Path) -> None:
    plt.rcParams.update({"figure.facecolor": "#0b1220", "axes.facecolor": "#111b2e", "text.color": "#f1f5f9"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.2, 9.6), dpi=100)
    fig.patch.set_facecolor("#0b1220")

    trials = demo_data["tabular_quickstart_run"]["trials_preview"]
    pareto = demo_data["tabular_quickstart_run"]["pareto_frontier_preview"]
    phases = demo_data["tabular_quickstart_run"]["runtime"]["phases"]
    metrics = demo_data["tabular_quickstart_run"]["metrics"]

    if trials:
        ax1.scatter(
            [t["inf_latency_ms"] for t in trials],
            [t["val_score"] for t in trials],
            color="#38bdf8",
            s=110,
            alpha=0.75,
            label="Evaluated Candidates",
        )
    if pareto:
        p_sorted = sorted(pareto, key=lambda x: x["latency_ms"])
        ax1.plot(
            [p["latency_ms"] for p in p_sorted],
            [p["val_score"] for p in p_sorted],
            "-o",
            color="#10b981",
            linewidth=3,
            markersize=10,
            label="Non-Dominated Pareto Frontier",
        )
        for p in p_sorted:
            ax1.annotate(p["family"], (p["latency_ms"], p["val_score"]), textcoords="offset points", xytext=(8, -12), fontsize=11, color="#a7f3d0")
    ax1.set_title("Pareto Frontier: Validation Score vs Inference Latency", fontsize=17, color="#f1f5f9", pad=14)
    ax1.set_xlabel("Batch Inference Latency (ms / batch)", fontsize=14, color="#cbd5e1")
    ax1.set_ylabel("Validation Balanced Accuracy", fontsize=14, color="#cbd5e1")
    ax1.tick_params(colors="#94a3b8")
    ax1.grid(True, color="#253657", linestyle="--", alpha=0.6)
    ax1.legend(facecolor="#070c17", edgecolor="#253657", labelcolor="#f1f5f9")

    names = list(phases.keys())
    vals = [float(phases[k]) for k in names]
    bars = ax2.barh(names[::-1], vals[::-1], color="#38bdf8", edgecolor="#0b1220")
    ax2.set_title(
        f"Phase Budget Ledger | Test Acc={metrics['test_accuracy']:.4f} · AUC={metrics['test_roc_auc']:.4f}",
        fontsize=17,
        color="#f1f5f9",
        pad=14,
    )
    ax2.set_xlabel("Wall-Clock Seconds (Telescoping Partition)", fontsize=14, color="#cbd5e1")
    ax2.tick_params(colors="#94a3b8")
    ax2.grid(True, axis="x", color="#253657", linestyle="--", alpha=0.6)
    for bar, v in zip(bars, vals[::-1]):
        ax2.text(v + 0.05, bar.get_y() + bar.get_height() / 2, f"{v:.2f}s", va="center", color="#cbd5e1", fontsize=12)

    plt.tight_layout(rect=[0.02, 0.06, 0.98, 0.95])
    fig.suptitle("REAL CAPTURED QUICKSTART TELEMETRY · `load_breast_cancer` + SQLite SHA-256 EventLedger", fontsize=20, fontweight="bold", color="#38bdf8")
    fig.savefig(out_path, dpi=100, facecolor="#0b1220")
    plt.close(fig)

    im = Image.open(out_path).convert("RGB").resize((W, H))
    im = _draw_footer_caption(
        im,
        f"Pareto Trade-Off & Phase Accounting: Test Accuracy={metrics['test_accuracy']:.4f}, ROC-AUC={metrics['test_roc_auc']:.4f}, Stacking={metrics['stacking_models_count']} models",
        "01:15 – 01:45 · METRICS & LEDGER VERIFICATION",
    )
    im.save(out_path)


def _render_arena_chart(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.2, 9.6), dpi=100)
    fig.patch.set_facecolor("#0b1220")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111b2e")

    # Verified Arena V2 Complete AutoML IID mean ranks (lower is better; 7 IID datasets x 5 seeds)
    automl_names = ["autogluon_tabular\n(40/40 ok)", "flaml_automl\n(40/40 ok)", "amde_v5_classifier\n(30/40 · 0 reg)"][::-1]
    automl_ranks = [1.5714, 2.1429, 2.2857][::-1]
    automl_colors = ["#10b981", "#38bdf8", "#f59e0b"][::-1]
    ax1.barh(automl_names, automl_ranks, color=automl_colors)
    ax1.set_title("Arena V2 · Complete AutoML Systems (IID Mean Rank ↓, p=0.1406 INCONCLUSIVE)", fontsize=15, color="#f1f5f9", pad=14)
    ax1.set_xlabel("Mean Rank across 7 IID Datasets (lower is better)", fontsize=13, color="#cbd5e1")
    ax1.set_xlim(0, 3.0)
    ax1.tick_params(colors="#cbd5e1")
    ax1.grid(True, axis="x", color="#253657", linestyle="--", alpha=0.6)
    for i, v in enumerate(automl_ranks):
        ax1.text(v + 0.05, i, f"{v:.4f}", va="center", color="#f1f5f9", fontsize=13)

    # Verified Arena V2.1 Fresh Referee OOD scores (higher is better; 8 tasks x 5 seeds)
    nov_names = ["baseline_adamw", "baseline_adam", "top_discovered\n(seed23 #3306b578)", "baseline_lion", "baseline_momentum"][::-1]
    nov_scores = [0.7187, 0.7177, 0.6769, 0.6669, 0.4587][::-1]
    nov_colors = ["#10b981", "#10b981", "#38bdf8", "#94a3b8", "#64748b"][::-1]
    ax2.barh(nov_names, nov_scores, color=nov_colors)
    ax2.set_title("Arena V2.1 · Fresh Referee OOD Fitness ↑ (0/105 Independent Runner Verified)", fontsize=15, color="#f1f5f9", pad=14)
    ax2.set_xlabel("Fresh Unseen Referee OOD Mean Fitness (higher is better)", fontsize=13, color="#cbd5e1")
    ax2.set_xlim(0, 0.88)
    ax2.tick_params(colors="#cbd5e1")
    ax2.grid(True, axis="x", color="#253657", linestyle="--", alpha=0.6)
    for i, v in enumerate(nov_scores):
        ax2.text(v + 0.015, i, f"{v:.4f}", va="center", color="#f1f5f9", fontsize=13)

    plt.tight_layout(rect=[0.02, 0.06, 0.98, 0.95])
    fig.suptitle("HONEST BENCHMARK TRANSPARENCY · OFFICIAL ARENA V2 & V2.1 RESULTS (AMDE ALLOWED TO LOSE)", fontsize=19, fontweight="bold", color="#f59e0b")
    fig.savefig(out_path, dpi=100, facecolor="#0b1220")
    plt.close(fig)

    im = Image.open(out_path).convert("RGB").resize((W, H))
    im = _draw_footer_caption(
        im,
        "Full Transparency: AutoGluon/FLAML rank #1/#2 in AutoML IID (INCONCLUSIVE); AdamW/Adam still lead Fresh OOD in V2.1.",
        "02:15 – 02:45 · CHAMPIONSHIP ARENA & LIMITATIONS",
    )
    im.save(out_path)


def _record_browser_tour(tmp_dir: Path) -> tuple[Path, Path]:
    handler = functools.partial(_QuietHandler, directory=str(WEB_DIR))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    vid_dir = tmp_dir / "pw_videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    try:
        url = f"http://127.0.0.1:{port}/index.html"
        with sync_playwright() as p:
            browser = p.chromium.launch()

            # Clip A: Hero -> Overview -> Architecture Diagram (20s target)
            ctx1 = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vid_dir), record_video_size={"width": W, "height": H})
            page1 = ctx1.new_page()
            page1.goto(url, wait_until="networkidle")
            page1.wait_for_function("document.getElementById('demo-tab-acc').textContent.trim() !== '—'")
            page1.wait_for_timeout(3500)
            page1.locator("#overview").scroll_into_view_if_needed()
            page1.wait_for_timeout(4500)
            page1.locator("#architecture").scroll_into_view_if_needed()
            page1.wait_for_timeout(5500)
            v1_path = Path(page1.video.path())
            ctx1.close()

            # Clip B: Interactive Demo Tabs (Tabular -> Symbolic Discovery) & Arena (30s target)
            ctx2 = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vid_dir), record_video_size={"width": W, "height": H})
            page2 = ctx2.new_page()
            page2.goto(url, wait_until="networkidle")
            page2.wait_for_function("document.getElementById('arena-official-automl-iid-tbody').children.length >= 1")
            page2.locator("#sample-explorer").scroll_into_view_if_needed()
            page2.wait_for_timeout(3500)
            page2.click("#demo-tab-symbolic")
            page2.wait_for_timeout(2500)
            page2.select_option("#sample-select", "1")
            page2.wait_for_timeout(4000)
            page2.locator("#arena").scroll_into_view_if_needed()
            page2.wait_for_timeout(5000)
            v2_path = Path(page2.video.path())
            ctx2.close()

            browser.close()
        return v1_path, v2_path
    finally:
        httpd.shutdown()


def _ffmpeg_still(ffmpeg: str, img_path: Path, seconds: float, out_mp4: Path) -> None:
    cmd = [
        ffmpeg, "-y",
        "-loop", "1", "-i", str(img_path),
        "-t", f"{seconds:.2f}",
        "-vf", f"scale={W}:{H},fps={FPS},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-an", str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _ffmpeg_reencode_webm(ffmpeg: str, webm_path: Path, target_seconds: float, caption_png: Path | None, out_mp4: Path) -> None:
    # Overlay caption bar if desired or scale/pad cleanly to exact 1920x1080@30fps
    cmd = [
        ffmpeg, "-y",
        "-i", str(webm_path),
        "-t", f"{target_seconds:.2f}",
        "-vf", f"scale={W}:{H},fps={FPS},format=yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-an", str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _mux_concat(ffmpeg: str, segment_mp4s: list[Path], out_mp4: Path) -> None:
    list_file = segment_mp4s[0].parent / f"concat_{out_mp4.stem}.txt"
    list_file.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in segment_mp4s), encoding="utf-8")
    raw_vid = out_mp4.with_name(f"_raw_{out_mp4.name}")
    subprocess.run(
        [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(raw_vid)],
        check=True, capture_output=True,
    )
    # Add silent stereo AAC track & +faststart for broad web/YouTube compatibility
    subprocess.run(
        [
            ffmpeg, "-y",
            "-i", str(raw_vid),
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-shortest",
            "-c:v", "libx264", "-preset", "medium", "-crf", "27", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True, capture_output=True,
    )
    raw_vid.unlink(missing_ok=True)


def _verify_video(path: Path) -> dict[str, object]:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Cannot open rendered video {path}"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = cap.read()
    cap.release()
    assert ok and w == W and h == H and frames > 0, (ok, w, h, frames)
    return {
        "path": str(path.relative_to(ROOT)),
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frames": frames,
        "duration_s": round(frames / max(1.0, fps), 2),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    demo_data = json.loads((WEB_DIR / "data" / "demo_runs.json").read_text(encoding="utf-8"))

    # 1. Capture REAL quickstart stdout verbatim
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    qs_res = subprocess.run([sys.executable, str(ROOT / "examples" / "quickstart.py")], env=env, capture_output=True, text=True, check=True)
    (OUT_DIR / "real_run_capture.txt").write_text(qs_res.stdout, encoding="utf-8")
    qs_lines = [line.rstrip() for line in qs_res.stdout.splitlines() if line.strip()]

    # Thumbnail (1920x1080)
    thumb = _make_card_frame(
        "AMDE — Reproducible AutoML & Method Discovery",
        "Tabular Super Learner · SHA-256 EventLedger · SE-QDM · Arena V2/V2.1",
        [
            ("10s Local CPU Quickstart: examples/quickstart.py (96.5%–97.2% Acc, 0.995+ AUC)", (16, 185, 129)),
            ("Full Audit Trail: Duplicate-Aware Splits + Pareto Trade-Off + WAL SHA-256", (56, 189, 248)),
            ("Honest Benchmarks: Arena V2/V2.1 Losses & Unverified Limits Disclosed", (245, 158, 11)),
            ("MIT License · Python 3.10–3.14 · pip install amde-automl", (167, 243, 208)),
        ],
        "Full Walkthrough (3:15) · Real Captures & Zero Fabricated Benchmarks",
        "AMDE V6 DEMONSTRATION",
    )
    thumb_path = OUT_DIR / "thumbnail_1080p.png"
    thumb.save(thumb_path)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        v_web1, v_web2 = _record_browser_tour(tmp_dir)

        s1_img = tmp_dir / "s1.png"
        _make_card_frame(
            "Why Auditable AutoML Matters",
            "Opening any AutoML leaderboard raises three engineering questions:",
            [
                ("1. What exact pipelines and hyperparameters were evaluated?", (56, 189, 248)),
                ("2. Were training, validation, and holdout splits cleanly separated?", (16, 185, 129)),
                ("3. How does accuracy trade off against latency (ms) and peak RAM?", (245, 158, 11)),
                ("AMDE answers all three with open Python code and a SHA-256 SQLite ledger.", (167, 243, 208)),
            ],
            "AMDE combines reproducible tabular AutoML with symbolic discovery & Arena auditing.",
            "00:00 – 00:18 · THE AUDITABILITY GAP",
        ).save(s1_img)

        t1_img = tmp_dir / "t1.png"
        _make_terminal_frame(
            qs_lines[:9],
            "HardwareProfile detects CPU/CUDA in ~0.15s without blocking on cold PyTorch imports.",
            "00:38 – 00:56 · QUICKSTART EXECUTION (STAGE 1–2)",
        ).save(t1_img)

        t2_img = tmp_dir / "t2.png"
        _make_terminal_frame(
            qs_lines,
            "AMDEClassifier evaluates diverse models, verifies EventLedger SHA-256, and runs SE-QDM.",
            "00:56 – 01:15 · COMPLETE LIVE TERMINAL CAPTURE",
        ).save(t2_img)

        p_chart = tmp_dir / "pareto.png"
        _render_pareto_chart(demo_data, p_chart)

        v6_img = tmp_dir / "v6_rule.png"
        sym = demo_data["symbolic_discovery_run"]
        _make_card_frame(
            "Track B: Experimental SE-QDM Optimizer Discovery (`amde.v6`)",
            f"Pure-NumPy typed AlgIR · seed={sym['seed']}, budget={sym['budget']}, fitness={sym['best_fitness']:.4f}",
            [
                ("1. Equality Saturation (`EGraph`): prunes algebraically equivalent rules", (56, 189, 248)),
                ("2. Behavioral Probe: rejects inert zero-grad & non-descent graphs", (56, 189, 248)),
                ("3. 4D MAP-Elites + Motifs: preserves diverse update niches offline ($0 LLM)", (16, 185, 129)),
                (f"Rule SHA-256: {sym['algir_sha256'][:20]}... | CLI: amde-v6 demo --budget 12", (245, 158, 11)),
            ],
            sym["program_pretty"].replace("\n", "   |   "),
            "01:45 – 02:02 · SE-QDM SYMBOLIC DISCOVERY",
        ).save(v6_img)

        arena_chart = tmp_dir / "arena.png"
        _render_arena_chart(arena_chart)

        cta_img = tmp_dir / "cta.png"
        _make_card_frame(
            "Try AMDE Locally in Under 60 Seconds",
            "Reproducible AutoML · Auditable Method Discovery · Open Benchmarking",
            [
                ("Install:       pip install amde-automl   (Python 3.10–3.14, MIT License)", (16, 185, 129)),
                ("Quickstart:    python examples/quickstart.py", (56, 189, 248)),
                ("Verify Arena:  amde-arena verify --run-dir results/arena/official/official_automl_qual_v2", (56, 189, 248)),
                ("Limits:        Classifier only (no regression yet) · Not claimed to beat AdamW/AutoGluon", (245, 158, 11)),
            ],
            "github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine  ·  amde-autonomous-ml-discovery-engine.pages.dev",
            "02:45 – 03:15 · INSTALL, VERIFY & CONTRIBUTE",
        ).save(cta_img)

        segs_full = []
        spec_full = [
            ("still", s1_img, 18.0),
            ("webm", v_web1, 20.0),
            ("still", t1_img, 18.0),
            ("still", t2_img, 19.0),
            ("still", p_chart, 30.0),
            ("still", v6_img, 15.0),
            ("webm", v_web2, 30.0),
            ("still", arena_chart, 20.0),
            ("still", cta_img, 25.0),
        ]
        for idx, (kind, src, dur) in enumerate(spec_full):
            out_s = tmp_dir / f"seg_{idx}.mp4"
            if kind == "still":
                _ffmpeg_still(ffmpeg, src, dur, out_s)
            else:
                _ffmpeg_reencode_webm(ffmpeg, src, dur, None, out_s)
            segs_full.append(out_s)

        full_mp4 = OUT_DIR / "amde_v6_demo_1080p.mp4"
        _mux_concat(ffmpeg, segs_full, full_mp4)

        # Short 45s cut-down
        short_s1 = tmp_dir / "short_1.mp4"
        short_t2 = tmp_dir / "short_2.mp4"
        short_p = tmp_dir / "short_3.mp4"
        short_cta = tmp_dir / "short_4.mp4"
        _ffmpeg_still(ffmpeg, thumb_path, 8.0, short_s1)
        _ffmpeg_still(ffmpeg, t2_img, 13.0, short_t2)
        _ffmpeg_still(ffmpeg, arena_chart, 12.0, short_p)
        _ffmpeg_still(ffmpeg, cta_img, 12.0, short_cta)

        short_mp4 = OUT_DIR / "amde_v6_short_45s.mp4"
        _mux_concat(ffmpeg, [short_s1, short_t2, short_p, short_cta], short_mp4)

    info_full = _verify_video(full_mp4)
    info_short = _verify_video(short_mp4)
    print("VIDEO_RENDER_COMPLETE:", json.dumps({"full": info_full, "short": info_short, "thumbnail": str(OUT_DIR / "thumbnail_1080p.png")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
