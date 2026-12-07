# AMDE v6 Preregistered Experimental Protocol

**Campaign ID:** `AMDE-V6-TECHNOLOGY-BREAKTHROUGH`  
**Preregistered Seeds:** `[11, 23, 37, 53, 71]` (`n = 5` independent seeds per method)  
**Hardware Policy:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, local CPU (`Intel Core i7-8850H`, 6 cores, memory `< 8 GiB`).

---

## 1. Non-Leakage Three-Tier Task Partition

| Tier | Access Control | Task Families |
| :--- | :--- | :--- |
| **Discovery (`D1–D6`)** | Used by search engines during candidate evaluation & constant polishing | `D1_ill_cond_quad` ($d=12, \kappa=10^3$), `D2_rosenbrock` ($d=10$), `D3_noisy_quad` ($d=12$), `D4_imbalanced_logreg` ($N=240, d=12$), `D5_huber_sparse` ($N=200, d=12$), `D6_rastrigin_basin` ($d=8$) |
| **Validation (`V1–V4`)** | Used strictly AFTER search to select top-K candidate and freeze scalar `lr` | `V1_aniso_quartic` ($d=12$), `V2_softmax_4class` ($N=280, d=10$), `V3_saddle_chain` ($d=10$), `V4_heavy_tail_noise` ($d=12$) |
| **Sealed OOD (`OOD1–OOD8`)** | Single-use token-gated `SealedOODSuite`; accessed ONCE at final verification with frozen `lr`; zero search feedback | `OOD1_highdim_quad` ($d=50$), `OOD2_breast_cancer_mlp` (`30->16->1`), `OOD3_wine_mlp` (`13->16->3`), `OOD4_digits_mlp` (`64->24->10`), `OOD5_diabetes_mlp` (`10->16->1`), `OOD6_drifting_optimum` ($d=16$), `OOD7_matrix_factorization` ($10\times 10$ rank-3, $d=60$), `OOD8_shifted_griewank` ($d=16$) |

### Bounded Task Score Metric (`[0.0, 1.0]`)
For each task with initial loss $L_0$, minimum seen/final finite loss $L_T$:
- Any non-finite update or $\|x\|_\infty > 10^6$ or severe late blowup ($L_T > 10 \cdot L_0 + 10$) receives score `0.0` and `diverged=True`.
- Otherwise, normalized log-improvement progress $s = \text{clip}\left(\frac{\log(L_0 + \epsilon) - \log(L_T + \epsilon)}{\log(L_0 + \epsilon) - \log(L^* + \epsilon) + 10^{-6}}, 0, 1\right)$ (blended with held-out classification accuracy / normalized MSE reduction on real ML split tasks `OOD2–OOD5`), preventing degenerate constant/blowup gaming.

---

## 2. Preregistered Hypotheses & Statistical Analysis Plan

### Hypothesis H1 — `SE-QDM` Search Efficiency & Discovery Quality
- **Methods (8 total, matched strict budget = 120 evaluations each over `D1–D6`, parallelized cleanly across `max_workers=5` CPU workers with `OMP_NUM_THREADS=1`):**
  1. `Random` (pure valid random program search)
  2. `StandardGP` (tournament selection + subtree mutation + subtree crossover, syntactic dedup only)
  3. `RegEvo_LionStyle` (aging regularized evolution tournament without E-Graph/QD/Motifs/Polish)
  4. `SEQDM_NoEGraph` (full `SE-QDM` minus algebraic E-Graph canonicalization)
  5. `SEQDM_NoQD` (full `SE-QDM` minus Behavioral MAP-Elites — uses scalar Top-16 Elite Archive)
  6. `SEQDM_NoMotifs` (full `SE-QDM` minus Wake-Sleep `MotifLibrary`)
  7. `SEQDM_NoPolish` (full `SE-QDM` minus budget-accounted `polish_constants`)
  8. `AMDE_V6_Full` (full `SE-QDM`: E-Graph + Behavioral Probe + MAP-Elites + Wake-Sleep Motifs + Budgeted Polish + Online Bandit)
- **Primary Endpoints:** Mean Discovery fitness (`D1–D6`), Validation fitness (`V1–V4`) of the per-seed Discovery champion, duplicate proposals avoided, and QD coverage/score.

### Hypothesis H2 — Sealed OOD Generalization & Independent PyTorch Verification
- **Protocol:** Freeze the best `AMDE_V6_Full` rule selected strictly on Validation (`V1–V4`) across seeds along with its frozen Validation `lr`. Open `SealedOODSuite` ONCE and compare paired per-family scores (`OOD1–OOD8`) against all 9 LR-tuned baselines (`sgd`, `momentum`, `nesterov`, `rmsprop`, `adam`, `adamw`, `lion`, `sign_sgd`, `adagrad`), where each baseline gets its own best `lr` on Validation (`V1–V4`) for strict parity!
- **Statistical Test:** Exact paired sign-flip test (`amde.research.statistics.paired_sign_flip`, $2^8 = 256$ permutations over 8 independent families, $\alpha = 0.05$ with Holm-Bonferroni correction across baselines) + 95% bootstrap CIs + independent `torch.autograd` MLP cross-check on `Breast Cancer` and `Wine`.

### Hypothesis H3 — Controlled Reversible Meta-Discovery (Track 05)
- **Protocol:** Split internal meta-benchmark cleanly into `meta_train = [D1, D2, D3, D4]` and `meta_val = [D5, D6, V1, V2]`. Search candidate `SearchPolicyGenome`s with `inner_budget=60`, `n_policy_candidates=8`, `meta_seeds=[101, 102]`. Promote only if meta-val improves over `SearchPolicyGenome.default()` without per-task regression $> 0.05$. Then evaluate `DefaultPolicy` vs `MetaDiscoveredPolicy` (5 seeds `[11, 23, 37, 53, 71]`, budget `120`) on **strictly held-out discovery tasks `[V3, V4]`** and inspect transfer of discovered optimizers to `OOD1–OOD8`! Also explicitly test rollback rejection on a deliberately degraded policy.
