# AMDE V6 — Global Launch Campaign Plan

**Status:** `PREPARED — REQUIRES OWNER REVIEW BEFORE EXTERNAL POSTING`  
**Package:** `amde-automl` (MIT License)  
**Primary Links:**
- Repository: `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine`
- Website & Saved Demo Explorer: `https://amde-autonomous-ml-discovery-engine.pages.dev/`
- PyPI Project: `https://pypi.org/project/amde-automl/`

---

## 1. Strategic Launch Thesis

Lead with **engineering honesty, reproducibility, and auditability** rather than claiming artificial AutoML accuracy supremacy. Developers on Hacker News, Reddit (`r/Python`, `r/MachineLearning` `[D]` thread), and Hugging Face respond strongly when an open-source author:
1. Gives a 10-second CPU quickstart that actually runs offline without API keys.
2. Explains concrete engineering internals (SHA-256 SQLite WAL `EventLedger`, Pareto trade-offs, PEP 562 lazy loading / fast hardware probing).
3. Publishes where competitors (`AutoGluon`, `FLAML`, `AdamW`) currently beat them (`INCONCLUSIVE` / `AMDE` classification-only gap).

---

## 2. Sequenced Multi-Channel Rollout (Owner Approval Required Per Gate)

| Phase | Timing | Channel / Action | Required Asset | Owner Action Needed |
|---|---|---|---|---|
| **Pre-Launch** | T-24h | Verify V6.0.0 PyPI install, GitHub Release `v6.0.0`, live Cloudflare Pages production URL, and playable YouTube video upload | [`YOUTUBE_METADATA.md`](video/YOUTUBE_METADATA.md) + `amde_v6_demo_1080p.mp4` | Owner verifies live release & uploads video to YouTube |
| **Day 1 (Tue/Wed ~14:00 UTC)** | 0h | Publish flagship technical blog / GitHub Release discussion post | [`ANNOUNCEMENT.md`](ANNOUNCEMENT.md), [`TECHNICAL_ARTICLE.md`](TECHNICAL_ARTICLE.md) | Owner reviews & publishes |
| **Day 1 (+1h)** | +1h | Submit **Show HN** using owner's own wording grounded in factual notes | [`SHOW_HN_NOTES.md`](SHOW_HN_NOTES.md) | Owner writes personal HN post & answers comments actively for 4+ hours |
| **Day 2** | +24h | Post open-source Python engineering showcase on **`r/Python`**; queue **`r/MachineLearning`** strictly for periodic **`[D] Self-Promotion Thread`** | [`REDDIT_DRAFTS.md`](REDDIT_DRAFTS.md) | Owner verifies subreddit rules & 90/10 participation compliance before posting |
| **Day 3–4** | +48h | Publish **Hugging Face** community post / Space note & X/LinkedIn/Vietnamese developer shares | [`HUGGING_FACE_LAUNCH.md`](HUGGING_FACE_LAUNCH.md), [`SOCIAL_POSTS.md`](SOCIAL_POSTS.md) | Owner approves & schedules social posts manually |
| **Week 1–4** | Ongoing | Track GitHub/PyPI adoption metrics, reproduce external bug reports, triage top 5 blockers | [`POST_LAUNCH_PLAN.md`](POST_LAUNCH_PLAN.md), [`ADOPTION_METRICS.md`](ADOPTION_METRICS.md) | Ongoing maintainer triage |

---

## 3. Hard Compliance Guardrails

- Never auto-post via bots or AI-generated spam accounts.
- Never ask friends/communities for upvotes (especially on Hacker News).
- Never cross-post identical copy across platforms; each draft is tailored to its community norms.
- Keep [`BENCHMARK_TRANSPARENCY.md`](BENCHMARK_TRANSPARENCY.md) linked from every technical announcement.
