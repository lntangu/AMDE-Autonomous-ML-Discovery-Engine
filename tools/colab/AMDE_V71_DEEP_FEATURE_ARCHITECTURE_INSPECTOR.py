# ==============================================================================
# AMDE-AUTOML v7.1 - DEEP FEATURE & ARCHITECTURE INSPECTOR (GOOGLE COLAB)
# Muc tieu: Quet toan bo tinh nang that + chay thu nghiem tung module dac trung
# Source supplied by the project maintainer; reportedly drafted with Gemini 4 Neon High.
# ==============================================================================
import importlib
import importlib.metadata
import inspect
import json
import os
import pkgutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

print("[1/4] Cai dat amde-automl v7.1 tren Google Colab...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "pandas", "numpy"], check=False)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "amde-automl==7.1.*"], check=False)
if r.returncode != 0:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "amde-automl"], check=True)

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.model_selection import train_test_split
import amde

dist = importlib.metadata.distribution("amde-automl")
pkg_root = Path(amde.__file__).parent

print("\n" + "=" * 84)
print(f"PACKAGE  : {dist.metadata.get('Name')} v{dist.version}")
print(f"SUMMARY  : {dist.metadata.get('Summary')}")
print(f"LICENSE  : {dist.metadata.get('License')}")
print(f"REQUIRES : {dist.requires}")
print("=" * 84)

# 1. LIET KE TOAN BO FILE BEN TRONG PACKAGE (TIM BINARY RUST, MODULE, ASSET)
print("\n[2/4] CAU TRUC FILE NOI BO:")
all_files = []
for p in sorted(pkg_root.rglob("*")):
    if p.is_file() and "__pycache__" not in str(p):
        rel = str(p.relative_to(pkg_root))
        sz = p.stat().st_size
        all_files.append((rel, sz))
        tag = " <-- [RUST/NATIVE CORE]" if p.suffix in (".so", ".pyd", ".dll", ".dylib") else ""
        print(f"  - {rel:48s} ({sz:>9,d} B){tag}")

# 2. QUET TOAN BO MODULE, CLASS, FUNCTION VA DOCSTRING
print("\n[3/4] BAN DO API & TINH NANG CHI TIET:")
api_catalog = {}
modules_to_scan = [amde]
for _, modname, _ in pkgutil.walk_packages(amde.__path__, prefix="amde."):
    try:
        modules_to_scan.append(importlib.import_module(modname))
    except Exception as e:
        print(f"  [Import Error] {modname}: {e}")

for mod in modules_to_scan:
    mname = mod.__name__
    entries = []
    for attr in dir(mod):
        if attr.startswith("_"):
            continue
        try:
            obj = getattr(mod, attr)
        except Exception:
            continue
        obj_mod = getattr(obj, "__module__", "") or ""
        if obj_mod != mname and mname != "amde":
            continue
        if inspect.isclass(obj):
            methods = {}
            for m_attr in dir(obj):
                if m_attr.startswith("_") and m_attr != "__init__":
                    continue
                try:
                    m_obj = getattr(obj, m_attr)
                    if callable(m_obj):
                        try:
                            sig = str(inspect.signature(m_obj))
                        except Exception:
                            sig = "(...)"
                        doc = (inspect.getdoc(m_obj) or "").strip().splitlines()
                        methods[m_attr] = {"sig": sig, "doc": doc[0] if doc else ""}
                except Exception:
                    pass
            cls_doc = (inspect.getdoc(obj) or "").strip()
            entries.append({"kind": "class", "name": attr, "doc": cls_doc[:300], "methods": methods})
        elif inspect.isfunction(obj) or inspect.isbuiltin(obj):
            try:
                sig = str(inspect.signature(obj))
            except Exception:
                sig = "(...)"
            doc = (inspect.getdoc(obj) or "").strip().splitlines()
            entries.append({"kind": "func", "name": attr, "sig": sig, "doc": doc[0] if doc else ""})
    if entries:
        api_catalog[mname] = entries
        print(f"\n>>> Module: {mname}")
        for ent in entries:
            if ent["kind"] == "class":
                print(f"  [Class] {ent['name']}")
                if ent["doc"]:
                    print(f"     Doc: {ent['doc'][:180]}")
                for mn, minfo in ent["methods"].items():
                    print(f"       .{mn}{minfo['sig']}  # {minfo['doc'][:90]}")
            else:
                print(f"  [Func]  {ent['name']}{ent['sig']}  # {ent['doc'][:90]}")

# 3. CHAY THUC NGHIEM TOAN BO TINH NANG DAC TRUNG TREN COLAB
print("\n" + "=" * 84)
print("[4/4] CHAY THUC NGHIEM CAC TINH NANG DAC TRUNG CUA AMDE v7.1:")
print("=" * 84)

from amde.wrapper import AMDEClassifier, AMDERegressor

# Test A: Fit nhanh tren Binary Classification va goi moi hook/method mo rong
d_bin = load_breast_cancer(as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(d_bin.data, d_bin.target.to_numpy(), test_size=0.25, random_state=42, stratify=d_bin.target)

clf = AMDEClassifier(time_budget=15)
t0 = time.perf_counter()
clf.fit(X_tr, y_tr)
print(f"\n[Test A - Binary Clf] Fit xong trong {time.perf_counter()-t0:.2f}s | Acc = {clf.score(X_te, y_te):.4f}")

# Thu goi tat ca cac thuoc tinh & phuong thuc khac ngoai fit/predict/score
skip_methods = {"fit", "predict", "predict_proba", "score", "get_params", "set_params"}
for attr in sorted(dir(clf)):
    if attr.startswith("_") or attr in skip_methods:
        continue
    try:
        val = getattr(clf, attr)
        if callable(val):
            sig = inspect.signature(val)
            req = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            if len(req) == 0:
                out = val()
                print(f"  -> clf.{attr}() => OK | Type={type(out).__name__} | Preview: {str(out)[:220]}")
            elif len(req) == 1:
                out = val(X_te.iloc[:10])
                print(f"  -> clf.{attr}(X) => OK | Type={type(out).__name__} | Preview: {str(out)[:220]}")
            else:
                print(f"  -> clf.{attr}{sig} => [Can them tham so]")
        else:
            print(f"  -> clf.{attr} (attr) => Type={type(val).__name__} | Preview: {str(val)[:220]}")
    except Exception as e:
        print(f"  -> clf.{attr} => [LOI {type(e).__name__}]: {str(e)[:180]}")

# Test B: Kiem tra sau tai sao Multiclass Digits bi sap diem (0.0182)
d_dig = load_digits(as_frame=True)
X_tr_d, X_te_d, y_tr_d, y_te_d = train_test_split(d_dig.data, d_dig.target.to_numpy(), test_size=0.2, random_state=42, stratify=d_dig.target)
clf_m = AMDEClassifier(time_budget=15)
clf_m.fit(X_tr_d, y_tr_d)
preds_m = clf_m.predict(X_te_d)
uniq_vals, uniq_cnts = np.unique(preds_m, return_counts=True)
print(f"\n[Test B - Multiclass Forensics] Phan bo lop du doan tren Digits (10 lop): {dict(zip(uniq_vals.tolist(), uniq_cnts.tolist()))}")
if callable(getattr(clf_m, "predict_proba", None)):
    try:
        proba_m = clf_m.predict_proba(X_te_d[:5])
        print(f"  predict_proba shape={np.asarray(proba_m).shape}, sample[0]={np.round(proba_m[0], 4)}")
    except Exception as e:
        print(f"  predict_proba loi: {type(e).__name__}: {e}")

# Test C: Regression & cac hook tuong ung
d_reg = load_diabetes(as_frame=True)
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(d_reg.data, d_reg.target.to_numpy(), test_size=0.2, random_state=42)
reg = AMDERegressor(time_budget=15)
reg.fit(X_tr_r, y_tr_r)
print(f"\n[Test C - Regression] Fit xong | R2 score = {reg.score(X_te_r, y_te_r):.4f}")

# Test D: In chi tiet README / Metadata mo ta day du neu co
readme_text = dist.metadata.get_payload() or ""
if readme_text.strip():
    print("\n" + "=" * 84)
    print("[METADATA DESCRIPTION / README TU PYPI]")
    print("=" * 84)
    print(readme_text[:6000])
