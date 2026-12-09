# Hacker News "Show HN" Submission Notes (For Owner Authorship)

**Status:** `PREPARED — OWNER MUST AUTHOR & SUBMIT IN OWN VOICE`  
**HN Guidelines Reference:** `https://news.ycombinator.com/showhn.html`

> **CRITICAL RULE:** Show HN requires the builder to submit something **anyone can immediately try out** (GitHub repo or live interactive demo), use their **own factual writing** (no AI hype/superlatives), leave the text box blank when submitting the URL (and post an author comment immediately below), **never solicit upvotes**, and stay available in the thread to answer technical questions.

---

## 1. Recommended Title Options (Max 80 chars, Exact `Show HN:` Prefix, Zero Hype)

Pick or adapt in your own words:
- `Show HN: AMDE – MIT-licensed tabular AutoML with SHA-256 ledger & Pareto archive` *(80 chars)*
- `Show HN: AMDE – Reproducible tabular AutoML and symbolic optimizer discovery` *(78 chars)*

## 2. Target URL to Submit (Link Post, Leave Body Text Empty)
`https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`  
*(Or the verified production Cloudflare Pages URL once deployed cleanly with zero console errors.)*

---

## 3. Factual Bullet Notes for Your Immediate First Comment

Use these verified technical facts to write a concise, candid 150–250 word top-level comment right after submitting:

- **Why I built it:** Wanted a lightweight MIT-licensed tabular AutoML classifier in Python (`3.10–3.14`) where engineers can inspect every evaluated pipeline, latency/accuracy trade-off, and a tamper-evident SQLite SHA-256 `EventLedger` — without requiring Java or external LLM API keys.
- **How to run it in ~10s:** `pip install amde-automl` (or clone + `python examples/quickstart.py`), which runs `AMDEClassifier` (`LightGBM + XGBoost + CatBoost + sklearn` Super Learner) on `load_breast_cancer` and verifies the SHA-256 ledger chain.
- **Bonus research track (`amde.v6` + `amde-arena`):** Includes an offline NumPy symbolic optimizer search engine (`SE_QDM_Engine` using E-Graph deduplication + 4D MAP-Elites over typed `AlgIR`) and an offline Dockerizable benchmarking harness (`amde-arena`).
- **Two honest engineering surprises we hit:**
  1. Importing `amde` / running `HardwareProfile.detect()` initially took `~4.15s` on Windows and `~2.83s` on Linux because `nvidia-smi` triggered an eager cold `import torch`. Switching to PEP 562 lazy exports + `nvidia-smi`/`importlib.metadata` probing cut cold import to `~0.1s` and `HardwareProfile.detect()` to `~0.15s`.
  2. In our own category-separated offline Docker Arena V2 (`8` OpenML tasks, `20s` CPU limit), AutoGluon (`1.5714` rank) and FLAML (`2.1429`) ranked ahead of `AMDEClassifier` (`2.2857`, `INCONCLUSIVE` at $p=0.1406$) — partly because `AMDEClassifier` doesn't support regression yet (`25%` unsupported rate on the 2 regression tasks). Likewise, tuned `AdamW` still beats `amde.v6` on fresh OOD optimization tasks.
- **What feedback I'm looking for:** Is tabular regression support (`AMDERegressor`) or independent third-party Arena runner verification more useful for your workflow?

---

## 4. Pre-Submit & Post-Submit HN Checklist
- [ ] Title starts with `Show HN:`, zero exclamation marks, zero "revolutionary/SOTA/game-changing" adjectives.
- [ ] Link resolves immediately with fast README / 10-second runnable `examples/quickstart.py` (no signup wall).
- [ ] Zero upvote solicitation on Discord, Slack, Reddit, or social media.
- [ ] Commit `2–4` hours of availability after posting to reply candidly to skepticism and architectural critiques.
