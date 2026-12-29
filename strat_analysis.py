# -*- coding: utf-8 -*-
"""
strat_analysis.py  (pure numpy, no torch)
分层统计 / 配对差异 / 非神经网络基线。由 FiLM_strat.py 调用。
"""
import csv
from collections import defaultdict, Counter
import numpy as np

STRATIFIERS = [
    "all", "category", "charge_group", "charge", "spin", "readout",
    "category|charge_group", "category|spin", "material", "defect_element",
]
CONSOLE_STRATIFIERS = ["all", "category", "defect_element", "charge_group", "spin",
                       "readout", "category|charge_group"]


def strata_labels(m):
    q = float(m["charge"])
    cg = "q=0" if abs(q) < 1e-9 else ("q>0" if q > 0 else "q<0")
    spin = ("spin-polarized"
            if (float(m["multiplicity"]) > 1 or float(m["delta_elec"]) > 0)
            else "spin-unpolarized")
    readout = "site" if m["use_site"] else "global_pool"
    parts = m["defect_type"].split("_")
    el = parts[1] if (m["category"] != "pristine" and len(parts) > 1) else "-"
    return {
        "defect_element": m["category"] + ":" + el,
        "all": "all",
        "category": m["category"],
        "charge_group": cg,
        "charge": "q=%+d" % int(round(q)),
        "spin": spin,
        "readout": readout,
        "category|charge_group": m["category"] + "|" + cg,
        "category|spin": m["category"] + "|" + spin,
        "material": m["mp_id"],
    }


def run_metrics(run):
    p, t = np.asarray(run["preds"]), np.asarray(run["trues"])
    err = p - t
    sst = float(np.sum((t - t.mean()) ** 2)) + 1e-12
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / sst),
    }


def run_strata_mae(run, meta):
    err = np.abs(np.asarray(run["preds"]) - np.asarray(run["trues"]))
    acc = defaultdict(list)
    for e, g in zip(err, run["gids"]):
        for s, l in strata_labels(meta[int(g)]).items():
            acc[(s, l)].append(float(e))
    return {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}


def _ms(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else 0.0)


def summarize_overall(runs, configs):
    rows = []
    for c in configs:
        rs = [r for r in runs if r["config"] == c]
        if not rs:
            continue
        ms = [run_metrics(r) for r in rs]
        row = {"config": c, "n_runs": len(rs)}
        for k in ("mae", "rmse", "r2"):
            m, s = _ms([x[k] for x in ms])
            row[k + "_mean"], row[k + "_std"] = round(m, 4), round(s, 4)
        row["best_epoch_mean"] = round(float(np.mean([r["best_epoch"] for r in rs])), 1)
        if "train_mae" in rs[0]:
            row["train_mae_mean"] = round(float(np.mean([r["train_mae"] for r in rs])), 2)
        rows.append(row)
    return rows


def summarize_decomposition(runs, meta, configs):
    """误差分解（不含完美晶体）：系列整体偏移(元素层面) / 系列内残差(电荷、位点层面)，
    以及预测的电荷斜率与真实斜率（系列 = 同材料同缺陷类型，仅取电荷态>=3 个的系列）。"""
    rows = []
    for c in configs:
        rs = [x for x in runs if x["config"] == c]
        if not rs:
            continue
        offs, wins, pris, slopes, true_sl = [], [], [], [], None
        for r in rs:
            pr, tr = np.asarray(r["preds"]), np.asarray(r["trues"])
            err = pr - tr
            series = defaultdict(list)
            for i, g in enumerate(r["gids"]):
                m = meta[int(g)]
                if m["category"] == "pristine":
                    pris.append(abs(err[i]))
                else:
                    series[m["mp_id"] + "|" + m["defect_type"]].append(i)
            off = wi = n = 0.0
            sl, tsl = [], []
            for key, idx in series.items():
                e = err[idx]
                n += len(idx)
                off += abs(e.mean()) * len(idx)
                wi += np.abs(e - e.mean()).sum()
                q = np.array([meta[int(r["gids"][i])]["charge"] for i in idx])
                if len(set(q.tolist())) >= 3:
                    sl.append(np.polyfit(q, pr[idx], 1)[0])
                    tsl.append(np.polyfit(q, tr[idx], 1)[0])
            if n > 0:
                offs.append(off / n)
                wins.append(wi / n)
            if sl:
                slopes.append(float(np.mean(sl)))
                true_sl = float(np.mean(tsl))
        row = {"config": c,
               "offset_MAE": round(float(np.mean(offs)), 2) if offs else "",
               "within_MAE": round(float(np.mean(wins)), 2) if wins else "",
               "pristine_MAE": round(float(np.mean(pris)), 2) if pris else ""}
        if slopes:
            m_, sd_ = _ms(slopes)
            row["pred_q_slope_mean"], row["pred_q_slope_std"] = round(m_, 2), round(sd_, 2)
            row["true_q_slope"] = round(true_sl, 2)
        rows.append(row)
    return rows


def summarize_strata(runs, meta, configs):
    cache = [run_strata_mae(r, meta) for r in runs]
    agg = defaultdict(lambda: ([], []))
    for r, st in zip(runs, cache):
        for (s, l), (mae, n) in st.items():
            agg[(s, l, r["config"])][0].append(mae)
            agg[(s, l, r["config"])][1].append(n)
    rows = []
    for (s, l, c), (maes, ns) in sorted(agg.items()):
        m, sd = _ms(maes)
        rows.append({"stratifier": s, "stratum": l, "config": c,
                     "n_runs_present": len(maes),
                     "mae_mean": round(m, 3), "mae_std": round(sd, 3),
                     "n_test_mean": round(float(np.mean(ns)), 1)})
    return rows, cache


def summarize_paired(runs, cache, configs, ref):
    idx = {(r["split_seed"], r["model_seed"], r["config"]): st
           for r, st in zip(runs, cache)}
    keys = sorted({(r["split_seed"], r["model_seed"]) for r in runs})
    rows = []
    strata_keys = sorted({k for st in cache for k in st})
    for c in configs:
        if c == ref:
            continue
        for (s, l) in strata_keys:
            diffs, ns = [], []
            for (ss, ms_) in keys:
                a = idx.get((ss, ms_, c), {}).get((s, l))
                b = idx.get((ss, ms_, ref), {}).get((s, l))
                if a is None or b is None:
                    continue
                diffs.append(a[0] - b[0])
                ns.append(b[1])
            if not diffs:
                continue
            m, sd = _ms(diffs)
            rows.append({"stratifier": s, "stratum": l, "config": c, "ref": ref,
                         "n_pairs": len(diffs),
                         "dMAE_mean(config-ref)": round(m, 3),
                         "dMAE_std": round(sd, 3),
                         "frac_config_better": round(float(np.mean(np.array(diffs) < 0)), 2),
                         "n_test_mean": round(float(np.mean(ns)), 1)})
    return rows


def comp_delta(sample):
    """缺陷相对完美超胞的成分变化 Counter（完美样本为空）。"""
    ps = sample.get("pristine_structure")
    if ps is None:
        return Counter()
    d = Counter(a["element"] for a in sample["structure"]["atoms"])
    p = Counter(a["element"] for a in ps["atoms"])
    return Counter({e: d.get(e, 0) - p.get(e, 0) for e in set(d) | set(p)})


def baselines(samples, targets, train_idx, test_idx, ridge=1e-2):
    """train_mean / elem_linear（[各元素成分变化量, q, q^2] 的无截距岭回归）两个非神经网络基线。"""
    y = np.asarray(targets, dtype=float)
    elems = sorted({e for s in samples for e in comp_delta(s)})
    col = {e: i for i, e in enumerate(elems)}

    def feat(s):
        v = np.zeros(len(elems) + 2)
        for e, n in comp_delta(s).items():
            v[col[e]] = n
        q = float(s.get("charge", 0))
        v[-2], v[-1] = q, q * q
        return v

    X = np.stack([feat(s) for s in samples])
    Xtr, ytr = X[train_idx], y[train_idx]
    w = np.linalg.solve(Xtr.T @ Xtr + ridge * np.eye(X.shape[1]), Xtr.T @ ytr)
    pred = X[test_idx] @ w
    out = {
        "train_mean_mae": float(np.mean(np.abs(y[test_idx] - ytr.mean()))),
        "elem_linear_mae": float(np.mean(np.abs(y[test_idx] - pred))),
    }
    seen = set()
    for i in train_idx:
        seen |= {e for e, n in comp_delta(samples[i]).items() if n != 0}
    unseen = 0
    for i in test_idx:
        if any(n != 0 and e not in seen for e, n in comp_delta(samples[i]).items()):
            unseen += 1
    out["test_samples_with_unseen_element_frac"] = unseen / max(len(test_idx), 1)
    return out


def write_csv(path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def fmt_table(rows, cols, title=""):
    if not rows:
        return ""
    data = [[str(r[c]) for c in cols] for r in rows]
    wid = [max(len(c), *(len(d[i]) for d in data)) for i, c in enumerate(cols)]
    lines = [title] if title else []
    lines.append("  ".join(c.ljust(wid[i]) for i, c in enumerate(cols)))
    lines.append("  ".join("-" * w for w in wid))
    for d in data:
        lines.append("  ".join(d[i].ljust(wid[i]) for i in range(len(cols))))
    return "\n".join(lines)
