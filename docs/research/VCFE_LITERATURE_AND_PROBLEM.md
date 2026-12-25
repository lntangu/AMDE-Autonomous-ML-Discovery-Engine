# VCFE — Literature Review, Prior-Art Comparison & Problem Formalization (G12)

**Date:** 2026-12-19 (UTC+07:00)  
**Status:** Research investigation complete (no VCFE efficacy claimed yet; blind benchmark pending G13–G15).  
**Evidence Standard:** Primary sources verified via web search; paywalled/abstract-only details explicitly labeled. No citations fabricated from memory.

## 1. Core Research Question

> **Can a resource-bounded, verification-first capability-diagnosis engine (VCFE) identify the true causal root cause(s) of optimization/discovery failures—including confounders, misleading symptoms, multi-cause failures, and non-identifiable cases—via actively selected controlled interventions under matched probe budgets, producing calibrated uncertainty estimates, justified abstentions, and replayable `CapabilityGapCertificate` artifacts on unseen causal-generator families?**

## 2. Mandatory Prior-Art Review & Evidence Grading

| System / Paper | Verified Source & Venue Status | Task Scope & Dataset | Evaluation Protocol & Metrics | Documented Limitations / Gaps | Tier |
|---|---|---|---|---|---|
| **ScienceAgentBench** (Chen et al.) | ICLR 2025 (`openreview` / `f12b4df26344f3be803c06b555252efe`) | 102 data-driven scientific workflow tasks across 44 publications & 4 disciplines (Bioinformatics, CompChem, GIS, Psychology) | Success Rate (SR), CodeBERTScore (CBS), LLM-as-judge (GPT-4o) for plots | Narrow data-analysis workflow scope (no experimental root-cause diagnosis); noisy proxy metrics (CBS, LLM-as-judge); SOTA agents solve ~32–34% independently; high API cost | Peer-reviewed (ICLR 2025) |
| **InnovatorBench** (Wu et al.) | `arXiv:2510.27598` (2025 preprint) | 20 long-horizon LLM research tasks across 6 pillars (data construction/filtering/aug, loss, reward, scaffold) in *ResearchGym* | Correctness, performance, output quality, uncertainty | Steep drops on mathematically delicate algorithm tasks; poor resource management / impatience; template overreliance; >11h horizons. Does **not** isolate causal failure mechanisms with blinded planted faults | Preprint (`arXiv`) |
| **MLR-Bench** (Chen, Xiong et al.) | `arXiv:2505.19955` (2025; NeurIPS listing) | 201 open-ended ML research tasks from NeurIPS/ICML/ICLR workshops across 9 subfields (`MLR-Agent` + `MLR-Judge`) | Stage-wise & overall research quality score, Innovation Index, judge-human alignment | Coding agents produced invalid/fabricated empirical results in ~80% of runs; LLM-as-judge risks stylistic bias; focuses on paper-writing lifecycle rather than causal capability diagnosis | Preprint / venue listing |
| **FIRE-Bench** (Wang, Bai et al.) | `arXiv:2602.02905` (2026 preprint) | Full-cycle insight rediscovery from recent ML papers parsed into hierarchical problem trees | F1 insight rediscovery score, stage breakdowns | Frontier agents <50 F1; high run-to-run variance; high-level planning & evidence-to-conclusion synthesis bottlenecks; reference-conformity bias; paper-memorization risk | Preprint (`arXiv`) |
| **CausalArena** (Li, Liu, Wang, Ye) | `arXiv:2609.11897` (2026 preprint) | Unified evolvable causal-discovery benchmark: synthetic, semantic operational, formula-grounded SCMs + real datasets; observational (1000) & mixed interventional (800+200) splits | F1, Precision, Recall, SHD/nSHD, SID, AUROC, AP | Substantial ranking instability across SCM families; pretraining-evaluation contamination risk on fixed static benchmarks; focuses on general DAG recovery rather than **active budgeted diagnosis of algorithm-failure causes with abstention & certificates** | Preprint (`arXiv`) |
| **RCAEval** (Pham, Zhang, Ha, Salim, Zhang) | `arXiv:2412.17015` (Dec 2024); WWW Companion '25 / FSE | 9 datasets (RE1/RE2/RE3), 735 real microservice failure cases across 3 apps (Online Boutique, Sock Shop, Train Ticket), 11 fault types, metrics/logs/traces, 15 baselines | AC@k (top-1/3/5), runtime efficiency | Passive **observational telemetry** post-hoc localization (no active `do(...)` experimental intervention loop, no non-identifiable abstention requirement, microservice domain rather than discovery/optimizer failures) | Peer-reviewed (WWW '25 / FSE) + open repo |
| **SDRCA** (Sun, Li, Yan) | *Journal of Systems and Software*, Vol. 240, 2026 (Elsevier PII `S0164-1212(26)00164-0`) | Software defect root cause analysis framework using causal reasoning `[ABSTRACT_ONLY — full text paywalled]` | Not verified from full text `[UNVERIFIED_METRICS]` | Applies causal reasoning to software defects; paywalled full text precludes verifying whether active budgeted experiments, multi-cause residual checks, or non-identifiable abstention exist | Peer-reviewed metadata / `[ABSTRACT_ONLY]` |

## 3. Novelty & Gap Assessment (Honest Positioning)

Comparing proposed VCFE element-by-element against closest prior art:

| Mechanism | Closest Prior Art | Relationship |
|---|---|---|
| Blinded failure localization over planted faults | `RCAEval`, `SDRCA` (`[ABSTRACT_ONLY]`) | **Existing concept (not novel on its own)** — RCAEval provides rigorous multi-source fault suites, but passively over telemetry logs. |
| Interventional causal evaluation across dynamic unseen families | `CausalArena` | **Incremental recombination** — adopts CausalArena's anti-memorization / dynamic unseen-family discipline and interventional splits, applied to failure diagnosis. |
| Failure of research agents on algorithmic & evidence synthesis tasks | `InnovatorBench`, `MLR-Bench`, `FIRE-Bench`, `ScienceAgentBench` | **Motivating evidence** — specifically, MLR-Bench's ~80% invalid/fabricated experimental rate and FIRE-Bench's evidence-to-conclusion fragility justify deterministic independent verification instead of LLM-as-judge. |
| **Active, budget-bounded `do(...)` diagnostic intervention loop + non-identifiable abstention + multi-cause residual check + deterministic replayable `CapabilityGapCertificate` on real optimizer execution** | Combined gap across `RCAEval` (passive telemetry), `CausalArena` (static mixed splits, no abstention/certificates), and research-agent benches (no causal root-cause intervention oracle) | **Targeted, falsifiable VCFE hypothesis** *(NOT claimed as a breakthrough or AGI claim — strictly an engineering-scientific synthesis to be tested against simpler active/rule baselines under matched budgets!)* |

**Explicit anti-overclaim check:** If a simple `static_rule_with_probes` baseline matches `vcfe_mvi` on blind holdout families at equal probe cost, we must **report that result honestly** and avoid inflating VCFE complexity.

## 4. Formal Problem Definition: Causal Capability Diagnosis

Let an execution system \(S\) attempt an evaluation task \(T\) under configuration \(c\) and resource budget \(B\). An observation vector \(o = \text{Obs}(S, T, c) \in \mathcal{O}\) summarizes measurable execution telemetry (loss trajectory, norms, step/wall budgets, backend identity, evaluation variance, shift indicator).

### Candidate Root-Cause Taxonomy (Explicitly Scoped)

| Cause ID | Mechanism | Identifiable via Permitted Interventions? |
|---|---|---|
| `NO_FAULT` | System reaches target loss cleanly under default budget | Yes (baseline check) |
| `RESOURCE_BUDGET_LIMIT` | Step/wall budget truncates a converging optimizer | Yes (`do_extend_steps`) |
| `STATE_MEMORY_INTERFERENCE` | Leaked stale `(m, v, prev_g)` state corrupts updates | Yes (`do_clean_state_reset`) |
| `REPRESENTATION_SCALING_DEFECT` | Extreme coordinate scale / anisotropy stalls gradient step | Yes (`do_recondition_features`) |
| `HYPERPARAM_SEARCH_POLICY` | Learning rate miscalibrated (too high or too low) | Yes (`do_tune_lr_sweep`) |
| `ALGORITHMIC_EXPRESSIVITY_LIMIT` | Current update rule (`sgd`) cannot solve geometry under matched budget | Yes (`do_upgrade_optimizer_family`) |
| `BACKEND_DEFECT` | Active execution kernel returns corrupted update/sign | Yes (`do_switch_reference_backend`) |
| `EVALUATOR_VERIFIER_FAULT` | Metric/loss oracle corrupted (flipped sign, offset, bias) | Yes (`do_independent_evaluator_check`) |
| `DATA_CORRUPTION_OR_NOISE` | Severe gradient outliers / noise prevent convergence | Yes (`do_denoise_gradients`) |
| `DISTRIBUTION_SHIFT` | Evaluation regime shifted relative to calibration reference | Yes (`do_check_shift_reference` / paired recheck) |
| `MULTI_CAUSE` | Set \(K \subset \mathcal{C}\), \(|K| = 2\) simultaneous non-redundant causes | Yes when both causal interventions permitted and budget suffices |
| `NON_IDENTIFIABLE` | Two distinct hidden causes yield indistinguishable observations under `allowed_interventions` | **NO — optimal output is `ABSTAIN`** |

### Identifiability & Abstention Rule

Two hidden fault configurations \(h_1 \neq h_2\) are **observationally indistinguishable under budget \(B\) and permitted action set \(\mathcal{A}\)** if for every adaptive sequence \(\pi\) of length \(\le B\) in \(\mathcal{A}\), the induced distributions over observations match within tolerance \(\epsilon\):

\[
\sup_{\pi: |\pi|\le B} d\!\left(\mathcal{L}(O_\pi \mid h_1),\; \mathcal{L}(O_\pi \mid h_2)\right) \le \epsilon.
\]

When posterior probability remains split across indistinguishable hypotheses (or maximum posterior \(< \tau_{\text{abstain}}\) when budget exhausts), the mathematically justified action is **`ABSTAIN` (`status="ABSTAIN_AMBIGUOUS"`)**, never forced guessing.

### Causal Criterion (Not Correlation)

A cause \(k\) is supported **only if** its associated controlled intervention \(a_k = \text{do}(\text{remediate } k)\) produces a verified outcome shift in the predicted direction exceeding threshold \(\delta_{\min}\) against the independent baseline observation (or, for `MULTI_CAUSE`, applying all interventions in \(K\) resolves the failure while no strict subset resolves it).
