# 03 — Global Championship II Charter

**Mission:** `AMDE-GC2-ULTIMATE-001`  
**Motto:** *The benchmark must be more trustworthy than its champion.*

## 1. Purpose
AMDE Global Championship II is an open, reproducible, resource-aware comparative evaluation of complete tabular AutoML systems. It evolves Championship Arena V2.1 (`1.0.0`) into Protocol `2.0.0` without altering any V1, V2, or V2.1 historical record.

## 2. Core Commitments
1. **Scientific Neutrality:** No benchmark design choice, metric, dataset filter, or contingency retry may favor AMDE. The platform remains equally credible when AMDE ranks 1st, 5th, or fails.
2. **Compute Discipline:** Total execution attempts are capped at **1,367** (`640` screening + `600` confirmatory + `80` robustness + `30` independent replay + `17` contingency reserve).
3. **Failure Visibility:** Crashes, timeouts, missing probabilities, and budget overruns receive explicit two-part failure accounting (`FailureClass` attribution and completion-rate tracking without arbitrary floor distortion)—never silent omission.
4. **Track Isolation:** Complete AutoML systems (`Main Track`), Tabular Foundation Models (`Track B`), Model-Only Baselines (`Track C`), and Discovery Systems (`Track D`) are never collapsed into one mixed ranking.
5. **Statistical Honesty:** Numerical rank #1 never implies statistical superiority unless Holm-Bonferroni (`alpha=0.05`) and pre-registered ROPE thresholds are jointly satisfied across independent dataset units (`>= 30` confirmatory datasets).
6. **Public Scrutiny:** Protocols, schemas, statistical analysis plans, raw results, SHA-256 manifests, errata, and governance appeals are open by default.
