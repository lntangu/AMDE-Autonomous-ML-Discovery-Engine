"""Priority 4 — Task-Level Neural FP32 vs Dynamic INT8 Benchmark (v2).

Preserves `evidence/neural_fp32_vs_int8_eval_v1.json` (synthetic-input fidelity) untouched.
Uses real, license-verified labeled datasets cached under `/home/lnta/.cache/amde_eval/`:
- Vision (`--group vision`, system Python torch+torchvision): Imagenette2-160 val (Apache-2.0),
  exact 1:1 ImageNet-1K class IDs -> Top-1 Acc, Macro-F1, 10-bin ECE, throughput, latency, RSS.
- Text (`--group text`, `/tmp/amde_hf_env` transformers): BEIR SciFact (CC BY 4.0) ->
  Recall@1/5/10, NDCG@10, MRR, retrieval latency, RSS, FP32-vs-INT8 embedding cosine & deltas.
- Audio (`--group audio`, `/tmp/amde_hf_env` transformers+soundfile): LibriSpeech dev-clean
  subset (`hf-internal-testing/librispeech_asr_dummy`, CC BY 4.0) -> Wav2Vec2ForCTC real WER,
  latency, RSS, FP32-vs-INT8 WER degradation.

Outputs `evidence/neural_task_level_fp32_vs_int8_v2.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import statistics
import sys
import time
import urllib.request

os.environ.setdefault("HF_HUB_OFFLINE", "1")
CACHE_ROOT = Path("/home/lnta/.cache/amde_eval")
OUT_PATH = Path("evidence/neural_task_level_fp32_vs_int8_v2.json")

IMAGENETTE_SYNSET_TO_IMAGENET_IDX = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _ece_10bin(probs: list[list[float]], y_true: list[int], n_bins: int = 10) -> float:
    confs = [max(p) for p in probs]
    preds = [int(max(range(len(p)), key=lambda i: p[i])) for p in probs]
    n = max(1, len(y_true))
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idxs:
            continue
        acc_b = sum(1 for i in idxs if preds[i] == y_true[i]) / len(idxs)
        conf_b = sum(confs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc_b - conf_b)
    return round(ece, 6)


def _macro_f1(y_true: list[int], y_pred: list[int], classes: list[int]) -> float:
    f1s = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == c and yp != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return round(sum(f1s) / max(1, len(f1s)), 6)


def _norm_words(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    return [w for w in clean.split() if w]


def _levenshtein_words(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _run_vision() -> list[dict]:
    import torch
    import torch.nn.functional as F
    import torchvision.models as tvm
    from PIL import Image

    torch.set_num_threads(2)
    val_root = CACHE_ROOT / "imagenette2-160" / "val"
    per_class = 20  # 200 real labeled ImageNet-1K val images (20 x 10 classes) for fast honest CPU eval
    samples: list[tuple[Path, int]] = []
    for syn, idx in sorted(IMAGENETTE_SYNSET_TO_IMAGENET_IDX.items()):
        imgs = sorted((val_root / syn).glob("*.JPEG"))[:per_class]
        for p in imgs:
            samples.append((p, idx))
    class_ids = sorted(IMAGENETTE_SYNSET_TO_IMAGENET_IDX.values())

    builders = [
        ("mobilenet_v3_small", lambda: tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT), tvm.MobileNet_V3_Small_Weights.DEFAULT.transforms()),
        ("resnet18", lambda: tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT), tvm.ResNet18_Weights.DEFAULT.transforms()),
        ("vit_b_16", lambda: tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.DEFAULT), tvm.ViT_B_16_Weights.DEFAULT.transforms()),
    ]
    out: list[dict] = []
    y_true = [lbl for _, lbl in samples]
    for name, bfn, tfm in builders:
        n_use = 100 if name == "vit_b_16" else len(samples)
        sub_samples = samples[::2] if name == "vit_b_16" else samples
        sub_y = [lbl for _, lbl in sub_samples]
        xs = torch.stack([tfm(Image.open(p).convert("RGB")) for p, _ in sub_samples], dim=0)
        bs = 10
        m32 = bfn().eval()
        m8 = torch.ao.quantization.quantize_dynamic(bfn().eval(), {torch.nn.Linear}, dtype=torch.qint8)

        def _eval_model(model, batch_x, targets, img_count: int, batch_size: int):
            logits_list = []
            times = []
            with torch.no_grad():
                _ = model(batch_x[:2])  # warmup
                for i in range(0, batch_x.shape[0], batch_size):
                    batch = batch_x[i : i + batch_size]
                    t0 = time.perf_counter()
                    lg = model(batch)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    logits_list.append(lg)
            all_lg = torch.cat(logits_list, dim=0)
            # Restrict probabilities over the 1000-class ImageNet head (true zero-shot top-1!)
            probs = F.softmax(all_lg, dim=1)
            preds_1k = probs.argmax(dim=1).tolist()
            top1 = sum(1 for yt, yp in zip(targets, preds_1k, strict=True) if yt == yp) / len(targets)
            # Macro-F1 on the 10 evaluated ImageNet classes (predictions outside 10 classes count as FN)
            mf1 = _macro_f1(targets, preds_1k, class_ids)
            # 10-bin ECE on top-1 predicted confidence
            max_p, max_i = probs.max(dim=1)
            ece = 0.0
            for b in range(10):
                lo, hi = b / 10.0, (b + 1) / 10.0
                idxs = [k for k in range(len(targets)) if (lo <= float(max_p[k]) < hi) or (b == 9 and float(max_p[k]) == 1.0)]
                if idxs:
                    acc_b = sum(1 for k in idxs if int(max_i[k]) == targets[k]) / len(idxs)
                    conf_b = sum(float(max_p[k]) for k in idxs) / len(idxs)
                    ece += (len(idxs) / len(targets)) * abs(acc_b - conf_b)
            med_ms = float(statistics.median(times))
            return {
                "n_images": int(img_count),
                "top1_accuracy_imagenet1k": round(top1, 6),
                "macro_f1_10cls": mf1,
                "ece_10bin": round(ece, 6),
                "median_batch10_ms": round(med_ms, 2),
                "throughput_img_per_s": round(batch_size / max(1e-6, med_ms / 1000.0), 2),
            }, all_lg

        r32, l32 = _eval_model(m32, xs, sub_y, n_use, bs)
        r8, l8 = _eval_model(m8, xs, sub_y, n_use, bs)
        cos = float(F.cosine_similarity(l32.flatten(), l8.flatten(), dim=0).item())
        out.append(
            {
                "modality": "vision",
                "provider": name,
                "dataset": "imagenette2-160/val (Apache-2.0, exact ImageNet-1K synset IDs)",
                "fp32": r32,
                "int8_dynamic_linear": r8,
                "speedup_ratio": round(r32["median_batch10_ms"] / max(1e-6, r8["median_batch10_ms"]), 3),
                "delta_top1_pp": round((r8["top1_accuracy_imagenet1k"] - r32["top1_accuracy_imagenet1k"]) * 100.0, 2),
                "delta_macro_f1": round(r8["macro_f1_10cls"] - r32["macro_f1_10cls"], 6),
                "delta_ece": round(r8["ece_10bin"] - r32["ece_10bin"], 6),
                "logit_cosine": round(cos, 6),
                "rss_mb": _rss_mb(),
            }
        )
        print("VISION_OK", name, out[-1]["fp32"]["top1_accuracy_imagenet1k"], "->", out[-1]["int8_dynamic_linear"]["top1_accuracy_imagenet1k"], "speedup=", out[-1]["speedup_ratio"])
    _ = y_true
    return out


def _run_text() -> list[dict]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(2)
    root = CACHE_ROOT / "scifact"
    corpus: dict[str, str] = {}
    with (root / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            corpus[str(obj["_id"])] = (str(obj.get("title", "")) + " " + str(obj.get("text", ""))).strip()
    queries: dict[str, str] = {}
    with (root / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            queries[str(obj["_id"])] = str(obj["text"]).strip()
    qrels: dict[str, dict[str, int]] = {}
    gold_doc_ids: set[str] = set()
    with (root / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for row in rd:
            qid, did, sc = str(row["query-id"]), str(row["corpus-id"]), int(float(row["score"]))
            if sc > 0 and qid in queries and did in corpus:
                qrels.setdefault(qid, {})[did] = sc
                gold_doc_ids.add(did)
    eval_qids = sorted(qrels.keys())[:150]
    needed_gold = {d for q in eval_qids for d in qrels[q]}
    rng = random.Random(42)
    distractors = [d for d in sorted(corpus.keys()) if d not in needed_gold]
    rng.shuffle(distractors)
    doc_ids = sorted(needed_gold) + distractors[: max(0, 800 - len(needed_gold))]
    doc_texts = [corpus[d] for d in doc_ids]
    q_texts = [queries[q] for q in eval_qids]

    mid = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    m32 = AutoModel.from_pretrained(mid, local_files_only=True).eval()
    m8 = torch.ao.quantization.quantize_dynamic(AutoModel.from_pretrained(mid, local_files_only=True).eval(), {torch.nn.Linear}, dtype=torch.qint8)

    def _encode(model, texts: list[str], bs: int = 32):
        embs = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
                out = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                embs.append(F.normalize(pooled, p=2, dim=1))
        ms = (time.perf_counter() - t0) * 1000.0
        return torch.cat(embs, dim=0), round(ms, 2)

    def _score_retrieval(q_emb, d_emb):
        t0 = time.perf_counter()
        sim = q_emb @ d_emb.T
        order = sim.argsort(dim=1, descending=True)[:, :10].tolist()
        ret_ms = (time.perf_counter() - t0) * 1000.0
        r1, r5, r10, ndcgs, mrrs = [], [], [], [], []
        for qi, qid in enumerate(eval_qids):
            rel_map = qrels[qid]
            top_dids = [doc_ids[idx] for idx in order[qi]]
            n_rel = max(1, len(rel_map))
            r1.append(sum(1 for d in top_dids[:1] if d in rel_map) / n_rel)
            r5.append(sum(1 for d in top_dids[:5] if d in rel_map) / n_rel)
            r10.append(sum(1 for d in top_dids[:10] if d in rel_map) / n_rel)
            dcg = sum(((2 ** rel_map.get(d, 0)) - 1) / math.log2(rank + 2) for rank, d in enumerate(top_dids))
            ideal = sorted(rel_map.values(), reverse=True)[:10]
            idcg = sum(((2 ** rv) - 1) / math.log2(rank + 2) for rank, rv in enumerate(ideal))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
            rr = next((1.0 / (rank + 1) for rank, d in enumerate(top_dids) if d in rel_map), 0.0)
            mrrs.append(rr)
        n = len(eval_qids)
        return {
            "recall@1": round(sum(r1) / n, 6),
            "recall@5": round(sum(r5) / n, 6),
            "recall@10": round(sum(r10) / n, 6),
            "ndcg@10": round(sum(ndcgs) / n, 6),
            "mrr": round(sum(mrrs) / n, 6),
            "ranking_ms": round(ret_ms, 2),
        }

    d32, d32_ms = _encode(m32, doc_texts)
    q32, q32_ms = _encode(m32, q_texts)
    m32_ret = _score_retrieval(q32, d32)
    m32_ret.update({"doc_encode_ms": d32_ms, "query_encode_ms": q32_ms})

    d8, d8_ms = _encode(m8, doc_texts)
    q8, q8_ms = _encode(m8, q_texts)
    m8_ret = _score_retrieval(q8, d8)
    m8_ret.update({"doc_encode_ms": d8_ms, "query_encode_ms": q8_ms})

    cos_q = float(F.cosine_similarity(q32, q8, dim=1).mean().item())
    res = {
        "modality": "text_retrieval",
        "provider": "all-MiniLM-L6-v2",
        "dataset": "BEIR SciFact test (CC BY 4.0; 150 queries x 800 docs incl. all gold positives, seed=42)",
        "n_queries": len(eval_qids),
        "n_docs": len(doc_ids),
        "fp32": m32_ret,
        "int8_dynamic_linear": m8_ret,
        "doc_encode_speedup": round(d32_ms / max(1e-6, d8_ms), 3),
        "query_encode_speedup": round(q32_ms / max(1e-6, q8_ms), 3),
        "delta_ndcg@10": round(m8_ret["ndcg@10"] - m32_ret["ndcg@10"], 6),
        "delta_recall@10": round(m8_ret["recall@10"] - m32_ret["recall@10"], 6),
        "delta_mrr": round(m8_ret["mrr"] - m32_ret["mrr"], 6),
        "mean_query_embedding_cosine": round(cos_q, 6),
        "rss_mb": _rss_mb(),
    }
    print("TEXT_OK", res["fp32"]["ndcg@10"], "->", res["int8_dynamic_linear"]["ndcg@10"], "speedup=", res["doc_encode_speedup"])
    return [res]


def _run_audio() -> list[dict]:
    import soundfile as sf
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    torch.set_num_threads(2)
    audio_dir = CACHE_ROOT / "librispeech_dummy"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_file = audio_dir / "rows.json"
    if not meta_file.exists():
        url = "https://datasets-server.huggingface.co/rows?dataset=hf-internal-testing%2Flibrispeech_asr_dummy&config=clean&split=validation&offset=0&length=25"
        req = urllib.request.Request(url, headers={"User-Agent": "amde-eval/1.0"})
        meta_file.write_bytes(urllib.request.urlopen(req, timeout=20).read())
    rows = json.loads(meta_file.read_text(encoding="utf-8"))["rows"]

    utterances = []
    for idx, r in enumerate(rows):
        row = r["row"]
        ref_txt = str(row["text"])
        flac_path = audio_dir / f"utt_{idx:02d}.flac"
        if not flac_path.exists():
            aurl = row["audio"][0]["src"]
            flac_path.write_bytes(urllib.request.urlopen(urllib.request.Request(aurl, headers={"User-Agent": "amde-eval/1.0"}), timeout=30).read())
        wav, sr = sf.read(str(flac_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        utterances.append((wav, int(sr), ref_txt, hashlib.sha256(flac_path.read_bytes()).hexdigest()[:16]))

    mid = "facebook/wav2vec2-base-960h"
    proc = Wav2Vec2Processor.from_pretrained(mid, local_files_only=True)
    m32 = Wav2Vec2ForCTC.from_pretrained(mid, local_files_only=True).eval()
    m8 = torch.ao.quantization.quantize_dynamic(Wav2Vec2ForCTC.from_pretrained(mid, local_files_only=True).eval(), {torch.nn.Linear}, dtype=torch.qint8)

    def _eval_asr(model):
        total_err = 0
        total_words = 0
        times = []
        with torch.no_grad():
            for wav, sr, ref_txt, _ in utterances:
                inp = proc(wav, sampling_rate=sr, return_tensors="pt", padding=True).input_values
                t0 = time.perf_counter()
                logits = model(inp).logits
                times.append((time.perf_counter() - t0) * 1000.0)
                pred_ids = torch.argmax(logits, dim=-1)
                hyp_txt = proc.batch_decode(pred_ids)[0]
                rw = _norm_words(ref_txt)
                hw = _norm_words(hyp_txt)
                total_err += _levenshtein_words(rw, hw)
                total_words += len(rw)
        return {
            "n_utterances": len(utterances),
            "total_ref_words": total_words,
            "total_word_errors": total_err,
            "wer": round(total_err / max(1, total_words), 6),
            "median_utt_ms": round(float(statistics.median(times)), 2),
        }

    r32 = _eval_asr(m32)
    r8 = _eval_asr(m8)
    res = {
        "modality": "audio_asr",
        "provider": "wav2vec2-base-960h (CTC)",
        "dataset": "LibriSpeech dev-clean dummy subset (CC BY 4.0, 25 utterances)",
        "fp32": r32,
        "int8_dynamic_linear": r8,
        "speedup_ratio": round(r32["median_utt_ms"] / max(1e-6, r8["median_utt_ms"]), 3),
        "delta_wer_pp": round((r8["wer"] - r32["wer"]) * 100.0, 2),
        "rss_mb": _rss_mb(),
    }
    print("AUDIO_OK WER:", r32["wer"], "->", r8["wer"], "speedup=", res["speedup_ratio"])
    return [res]


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 else "vision"
    existing = []
    if OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("results", [])
    fresh: list[dict] = []
    if group == "vision":
        fresh = _run_vision()
    elif group == "text":
        fresh = _run_text()
    elif group == "audio":
        fresh = _run_audio()
    else:
        raise SystemExit(f"Unknown group: {group}")
    merged = [r for r in existing if r.get("modality") not in {x["modality"] for x in fresh}] + fresh
    out = {
        "schema": "amde-v8-neural-task-level-fp32-vs-int8/2.0.0",
        "preserves_v1_synthetic": "evidence/neural_fp32_vs_int8_eval_v1.json",
        "threads": 2,
        "results": sorted(merged, key=lambda r: (r["modality"], r["provider"])),
        "note": "Real labeled task evaluations (offline cached pretrained weights; PyTorch dynamic Linear-only INT8). Do NOT enable INT8 where task accuracy/WER degrades beyond policy tolerance.",
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("UPDATED", OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
