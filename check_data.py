#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_shift.py —— 只需 numpy。检验“某些材料的所有缺陷标签带有同一个整体偏移”。

依据：check_offsets 的输出里，同一对材料之间，不同缺陷类型的 ΔE 差几乎相同
  （例如 mp-1245098 与 mp-1044853：Cr 替位差 −102.6、O 空位差 −103.2 eV）。
  化学效应不会让“去掉 Ti”“去掉 O”“去掉 Sn”恰好差同一个数；一个材料层面的常数偏移会。

留一缺陷类型检验（leave-one-defect-type-out）：
  对每个 (材料 m, 缺陷类型 d)：把 m 里 d 以外的缺陷用来估计 m 的偏移 s_m，再预测 d。
  对比三种协议在同一批被留出样本上的 MAE：
    A. 留一材料（整个材料 m 留出，无偏移项）            —— 与 check_offsets 的 B 相同
    B. 留一缺陷类型，无偏移项
    C. 留一缺陷类型，有材料偏移项 s_m                    —— 若 C 远小于 A、B，偏移假设成立
模型: ΔE = Σ ε_e·Δn_e + a·q + b·q² (+ s_m)，岭 λ=1e-2；完美晶体不参与（其标签恒为 0）。
"""
import argparse
import json
from collections import Counter, defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="cp2k_gnn_data.json")
args = ap.parse_args()
raw = json.load(open(args.data, encoding="utf-8"))

rows = []
for mp, system in raw["systems"].items():
    pst = system["pristine"]["structure"] if (system.get("pristine") and system["pristine"].get("has_structure")) else None
    for d in system.get("defects", []):
        if not d.get("has_structure") or pst is None:
            continue
        cd = Counter(a["element"] for a in d["structure"]["atoms"])
        cp = Counter(a["element"] for a in pst["atoms"])
        dn = {e: cd.get(e, 0) - cp.get(e, 0) for e in set(cd) | set(cp)}
        rows.append(dict(mp=mp, dt=d["defect_type"], q=float(d.get("inp_charge", 0)),
                         y=float(d.get("energy_diff_ev", d.get("energy_ev", 0.0))),
                         dn={e: n for e, n in dn.items() if n}))
mats = sorted({r["mp"] for r in rows})
elems = sorted({e for r in rows for e in r["dn"]})
V, M = len(elems), len(mats)
ci = {e: i for i, e in enumerate(elems)}
mi = {m: i for i, m in enumerate(mats)}
N = len(rows)
X = np.zeros((N, V + 2 + M))
for i, r in enumerate(rows):
    for e, n in r["dn"].items():
        X[i, ci[e]] = n
    X[i, V], X[i, V + 1] = r["q"], r["q"] ** 2
    X[i, V + 2 + mi[r["mp"]]] = 1.0
y = np.array([r["y"] for r in rows])
LAM = 1e-2


def fit(tr, shift):
    cols = list(range(V + 2)) + (list(range(V + 2, V + 2 + M)) if shift else [])
    A = X[np.ix_(tr, cols)]
    w = np.linalg.solve(A.T @ A + LAM * np.eye(len(cols)), A.T @ y[tr])
    full = np.zeros(X.shape[1]); full[cols] = w
    return full


def in_span(tr, i):
    D = X[np.ix_(tr, list(range(V)))]
    _, s, Vt = np.linalg.svd(D, full_matrices=False)
    k = int((s > 1e-8 * s.max()).sum())
    v = X[i, :V]
    return np.linalg.norm(v - Vt[:k].T @ (Vt[:k] @ v)) < 1e-6 * max(1.0, np.linalg.norm(v))


res = defaultdict(lambda: defaultdict(list))
skipped = 0
for m in mats:
    idx_m = [i for i, r in enumerate(rows) if r["mp"] == m]
    types = sorted({rows[i]["dt"] for i in idx_m})
    for d in types:
        te = [i for i in idx_m if rows[i]["dt"] == d]
        others_in_m = [i for i in idx_m if rows[i]["dt"] != d]
        if not others_in_m:
            continue
        tr_lodo = [i for i in range(N) if i not in set(te)]
        tr_lomo = [i for i in range(N) if rows[i]["mp"] != m]
        if not all(in_span(tr_lodo, i) for i in te) or not all(in_span(tr_lomo, i) for i in te):
            skipped += len(te)
            continue
        wA, wB, wC = fit(tr_lomo, False), fit(tr_lodo, False), fit(tr_lodo, True)
        for i in te:
            res[m]["A"].append(abs(X[i] @ wA - y[i]))
            res[m]["B"].append(abs(X[i] @ wB - y[i]))
            res[m]["C"].append(abs(X[i] @ wC - y[i]))

allA = np.concatenate([res[m]["A"] for m in res]); allB = np.concatenate([res[m]["B"] for m in res])
allC = np.concatenate([res[m]["C"] for m in res])
print(f"评估样本 {len(allA)}（因 Δn 不可辨识而跳过 {skipped}）")
print(f"  A 留一材料，无偏移项        MAE = {allA.mean():7.2f} eV")
print(f"  B 留一缺陷类型，无偏移项    MAE = {allB.mean():7.2f} eV")
print(f"  C 留一缺陷类型，有偏移项    MAE = {allC.mean():7.2f} eV")
w_all = fit(list(range(N)), True)
s = w_all[V + 2:]
print("\n逐材料：n / MAE(A) / MAE(B) / MAE(C) / 估计偏移 s_m（相对中位数，eV）")
for m in mats:
    if m in res:
        print(f"  {m:<12s} {len(res[m]['A']):4d} {np.mean(res[m]['A']):8.1f} {np.mean(res[m]['B']):8.1f} "
              f"{np.mean(res[m]['C']):8.1f} {s[mi[m]] - np.median(s):9.1f}")
    else:
        print(f"  {m:<12s}    - (只有一种缺陷，无法做该检验)             {s[mi[m]] - np.median(s):9.1f}")
