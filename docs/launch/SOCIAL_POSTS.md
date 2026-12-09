# Global Social Media Drafts (English & Vietnamese)

**Status:** `PREPARED — REQUIRES FINAL OWNER APPROVAL BEFORE ANY POSTING`  
**Policy:** Zero fabricated stars/downloads/claims, distinct platform-native framing, honest limitations included.

---

## 1. X (Twitter) 4-Post Technical Thread

**Post 1/4:**  
We just released **AMDE V6 (`amde-automl`)** — an MIT-licensed Python toolkit for **reproducible tabular AutoML**, **offline symbolic optimizer discovery**, and **benchmarking where our own tool is allowed to lose**.  
Try it locally in ~10s on CPU:  
`pip install amde-automl && python examples/quickstart.py`  
https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine

**Post 2/4:**  
Why build another tabular AutoML wrapper? Auditability.  
`AMDEClassifier` logs every evaluation into a SHA-256 hash-chained SQLite WAL `EventLedger`, enforces duplicate-aware splits + training-only preprocessing, and returns a Pareto frontier of accuracy vs. batch latency vs. RAM alongside an L2 Super Learner.

**Post 3/4:**  
Engineering win while hardening V6: `HardwareProfile.detect()` was silently paying a ~4.1s cold `import torch` penalty on Windows & ~2.8s on Linux WSL2 when `nvidia-smi` existed.  
Moving to PEP 562 lazy root exports + non-blocking `nvidia-smi` probing cut cold import >30x (3.7s -> ~0.1s).

**Post 4/4:**  
Empirical honesty matters: in our offline Docker Championship Arena V2/V2.1, AutoGluon & FLAML led `AMDEClassifier` on AutoML IID (`INCONCLUSIVE`, plus AMDE is classification-only right now), and tuned `AdamW`/`Adam` still beat `amde.v6` on fresh OOD tasks.  
Full raw evidence: https://amde-autonomous-ml-discovery-engine.pages.dev/

---

## 2. LinkedIn Technical Post

```text
What happens when an open-source AutoML library is intentionally designed to lose its own benchmark?

Over the past month, we built and released AMDE V6 (`amde-automl`), an MIT-licensed Python package combining three separated layers:
1. Production Tabular AutoML (`AMDEClassifier`): scikit-learn-compatible Super Learner (LightGBM, XGBoost, CatBoost, Trees, MLP, Linear, KernelSVC) with duplicate-aware splits, latency/memory/accuracy Pareto frontier, and a tamper-evident SHA-256 SQLite WAL `EventLedger`.
2. Experimental Symbolic Optimizer Discovery (`amde.v6`): offline NumPy search over typed `AlgIR` update rules using E-Graph deduplication, behavioral probes, and 4D MAP-Elites.
3. Championship Arena (`amde-arena`): an offline Docker benchmarking harness enforcing strict separation between full AutoML systems and standalone models, with dataset-clustered Holm-adjusted statistics.

Instead of hiding inconclusive or unfavorable comparisons, we published every V1 -> V2 -> V2.1 bundle openly:
- AutoGluon (rank 1.5714) and FLAML (2.1429) led AMDE (2.2857, verdict INCONCLUSIVE) in our 8-dataset CPU qualification (`AMDEClassifier` currently supports classification only).
- Tuned AdamW (0.7187) and Adam (0.7177) still outperformed our top discovered AlgIR optimizer (0.6769) on fresh unseen OOD suites.

If you care about reproducible tabular pipelines on CPU or rigorous AutoML benchmarking, try the 10-second quickstart (`python examples/quickstart.py`) and open an issue with your feedback.

Repository: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
Static Explorer: https://amde-autonomous-ml-discovery-engine.pages.dev/
```

---

## 3. YouTube Community Tab Post

```text
New demo video + AMDE V6 release! See `examples/quickstart.py` run live in ~10 seconds on CPU (LightGBM/XGBoost/CatBoost Super Learner + SHA-256 SQLite EventLedger verification), explore `amde.v6` symbolic optimizer discovery, and inspect our unedited Championship Arena V2/V2.1 results—including where AutoGluon, FLAML, and AdamW ranked ahead of AMDE.

Repo: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
Portal: https://amde-autonomous-ml-discovery-engine.pages.dev/
```

---

## 4. Vietnamese ML Community Post (Viblo / Facebook / LinkedIn VN)

```markdown
Chia sẻ dự án mã nguồn mở **AMDE V6 (`amde-automl`)** — thư viện AutoML cho dữ liệu dạng bảng và thử nghiệm khám phá thuật toán tối ưu bằng Python (giấy phép MIT, chạy thuần CPU).

Điểm khác biệt kỹ thuật chính của AMDE:
1. **Minh bạch & Có thể kiểm toán (`AMDEClassifier`):** Tự động tách tập tránh rò rỉ dữ liệu trùng lặp, ghi nhận toàn bộ lịch sử thử nghiệm vào SQLite WAL `EventLedger` với chuỗi băm SHA-256, và giữ đường biên Pareto giữa độ chính xác, độ trễ suy luận và RAM.
2. **Khám phá công thức tối ưu hóa (`amde.v6`):** Chạy hoàn toàn offline bằng NumPy (`SE-QDM + E-Graph + MAP-Elites`) không cần LLM API.
3. **Đấu trường kiểm chuẩn trung thực (`amde-arena`):** Chạy tách biệt giữa hệ thống AutoML hoàn chỉnh và mô hình đơn lẻ, công bố cả kết quả chưa vượt qua AutoGluon/FLAML/AdamW kèm mã băm `SHA256SUMS.txt` để cộng đồng tự kiểm chứng.

Chạy thử trong 10 giây trên CPU:
`pip install amde-automl && python examples/quickstart.py`

Tài liệu bắt đầu tiếng Việt: `docs/GETTING_STARTED_VI.md`
GitHub: https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine
```
