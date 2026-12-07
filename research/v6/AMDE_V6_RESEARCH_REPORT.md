# AMDE v6.0.0b1 Research Report — Autonomous Method Discovery (`SE-QDM`)

**Classification:** `V6_RESEARCH_COMPLETE` (local verified experimental foundation; remote public distribution documented cleanly with honest limitations)  
**Primary Author:** LNTA (`dutubelnta@gmail.com`)  
**Reproducible Artifacts:** [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md) · [`artifacts/campaign_manifest.json`](artifacts/campaign_manifest.json)

---

## 1. Executive Summary

AMDE v6 introduces **SE-QDM** (Saturation-Guided E-Graph + Behavioral MAP-Elites + Wake-Sleep Motif Library + Gated Constant Polishing + Controlled Reversible Meta-Discovery) operating over typed stateful vectorized optimization programs (`AlgIR`). In contrast to pure LLM code-mutation wrappers, SE-QDM executes deterministically on standard CPU Python/NumPy without mandatory LLM API keys or GPUs.

---

## 2. Prior-Art Comparison (Verified Primary Literature vs Head-to-Head Results)

| System / Family | Published Reference | Execution Substrate | What AMDE v6 Compares Directly vs Does Not Claim |
| :--- | :--- | :--- | :--- |
| **AlphaEvolve** | `arXiv:2506.13131` (Novikov et al., 2025) | LLM ensembles + evolutionary evaluators | **Literature comparison only.** AlphaEvolve targets general multi-language code synthesis with Frontier LLMs. AMDE v6 targets compact typed tensor DSL rules (`AlgIR`) locally with algebraic canonicalization (`EGraph`) and zero API cost; AMDE v6 makes **no** claim of outperforming AlphaEvolve. |
| **AI Scientist v1/v2** | `arXiv:2408.06292`, `arXiv:2504.08066` | Autonomous LLM paper/experiment pipeline | Different scope (end-to-end ML paper generation vs optimizer synthesis). |
| **OpenEvolve / CodeEvolve / ShinkaEvolve** | `arXiv:2510.14150`, `arXiv:2509.19349` | LLM-guided program evolution | Open-source LLM evolutionary frameworks; not benchmarked head-to-head against AMDE v6 in this release because no LLM provider keys are embedded. |
| **Lion / Aging Regularized Evolution** | `arXiv:2302.06675` (Chen et al., 2023) | Symbolic tensor ops + aging tournament | **Direct Head-to-Head (`RegEvo_LionStyle`):** Matched `budget=120` across 5 seeds. `AMDE_V6_Full` achieved higher Discovery median (`0.6434` vs `0.6249`) with algebraic (`20.2`) & behavioral (`86.8`) duplicate elimination, while `RegEvo_LionStyle` had lower variance (`0.000067` vs `0.001643`) and higher Validation mean (`0.5788` vs `0.5696`). On Sealed OOD, human-designed `Lion` (`0.7612`) outperformed AMDE's selected `seed=37` champion (`0.4461`). |
| **Standard GP / Random Search** | Koza GP / uniform valid AST sampling | `Random`, `StandardGP` baselines | **Direct Head-to-Head:** `AMDE_V6_Full` outperformed `Random` in 4/5 Discovery seeds and 3/5 Validation seeds. `StandardGP` reached slightly higher Validation mean (`0.6234`) than `AMDE_V6_Full` (`0.5696`). |

---

## 3. Honest Epistemic Ledger (`v6.0.0b1`)

| Claim | Status | Empirical Evidence |
| :--- | :---: | :--- |
| Typed stateful vectorized `AlgIR` + differential scalar verification | **VERIFIED** | 21/21 unit tests + `max_abs_diff = 0.0` in Campaign 2 adversarial suite |
| Equality-saturation `EGraph` collapses algebraic duplicates safely | **VERIFIED** | Mean `20.2` algebraic skips/run; typed `(eclass, IRType)` extraction fixed |
| `BehavioralProbe` rejects constant drift & sign-asymmetric rules | **VERIFIED** | Campaign 2 eliminated `seed=53`-style constant-offset cheats observed in Campaign 1 |
| Controlled MetaGate rejects non-generalizing policy & preserves state | **VERIFIED** | `REJECTED_ROLLBACK` triggered in Experiment 3 (`0.6470 -> 0.6470`, `delta=0.0` held-out) |
| Discovered rule beats `Random` on Discovery median & 4/5 seeds | **EXPERIMENTALLY_SUPPORTED** | Disc median `0.6434` vs `0.5972`; W/L/T `4/1/0` |
| Single-seed potential (`seed=23`) reaches `0.8383` OOD (above `RMSProp`/`Adam`/`Lion`) | **PROMISING_BUT_UNVERIFIED** | Observed in per-seed post-hoc OOD sweep (`seed=23` `OOD=0.8383`), NOT reliably selected pre-OOD at `budget=120` |
| Selected champion reliably outperforms `Adam`/`RMSProp`/`Lion` on Sealed OOD | **REJECTED** | Pre-OOD selected `seed=37` scored `0.4461` (`OOD1` diverged) vs `RMSProp` `0.8146`, `Adam` `0.7999`, `Lion` `0.7612` |

---

## 4. Scientific Conclusions & Engineering Value

1. **Public Beta Qualification:** Although `AMDE_V6_Full` does **not** establish universal optimizer dominance over Adam/RMSProp/Lion at `budget=120`, every safety, provenance, algebraic canonicalization, adversarial verification, and rollback mechanism works reproducibly on standard CPU hardware. That qualifies AMDE v6 cleanly as an **experimental public beta (`6.0.0b1`)** with full limitation disclosure.
2. **Next Research Priority (Post-`6.0.0b1`):** Add high-condition-number Hessian scaling checks to the Validation selection tier so brittle candidates like `seed=37` (which pass benign Validation yet diverge on `OOD1_highdim_quad`) are filtered out pre-OOD in favor of robust normalizers like `seed=23`.
