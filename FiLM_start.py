#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FiLM_strat.py —— 在 FiLM_exp.py 基础上的分层对照实验脚本（不修改原脚本）
==========================================================================
回应审稿意见 3：同一数据划分下的对照 + 按缺陷类别/电荷态/自旋状态分层的误差。

与 FiLM_exp.py 保持一致的部分：元素先验、几何辅助函数、图构建、
SiteReadoutNet 主体（3 层 GATv2 + 位点读出 + Gate/FiLM）、超参数。

相对 FiLM_exp.py 的改动（均为评估协议，不改变模型结构）：
  1. 增加验证集（按材料分组，从训练集中再切出），用验证集选 epoch 与早停；
     原脚本是用测试集 MAE 选 best epoch 并早停，这会使测试指标偏乐观。
     加 --legacy 可复现原协议（用于核对 66.4 / 46.4 / 55.2）。
  2. 特征标准化统计量只用训练集（--legacy 时与原脚本一致，用全部样本）。
  3. 支持 多个划分种子 × 多个模型种子，所有配置在同一划分上比较，并做配对差异。
  4. 条件向量通道可选：用于隔离“哪些条件真正起作用”
        NoCond / Gate / FiLM / FiLM_noQ / FiLM_elec3 / FiLM_q / FiLM_struct2
  5. 输出分层误差（缺陷类别、电荷态、自旋、读出方式、材料）及非神经网络基线。

注意：目标量是 E_缺陷 − E_完美（eV，CP2K/PBE，单点，无化学势与电荷修正），
      不是严格意义上的形成能，本脚本统一称 ΔE。

元素编码实验梯子（--suite elem，默认）：先把“已知元素”的参考能量做准
  NoCond          基线网络（无条件）
  L1_emb          + 按元素查表的可学习嵌入（拼接到节点特征）
  L2_ref0         + 逐元素参考能头：ΔE = Σ_i Δn_i·ε_i + 网络输出，ε 零初始化、可学习
  L2_refLS        同上，ε 由训练集最小二乘初始化后继续微调
  L12_emb_refLS   L1 + L2
  FiLM_q / FiLM_q_refLS  在上面基础上只用电荷做 FiLM，看条件融合
  （--suite cond 为原先的 7 组条件对照；--suite all 为全部）
说明：参考能头只含元素项，不含 q、q²，电荷效应仍留给网络，便于检验 FiLM。
      “逐原子求和读出”暂未实现：ΔE 是缺陷与完美两个体系总能量之差，
      单图读出下求和没有良定义，需要双图（缺陷减完美）重构，见说明。
训练误差日志：每次训练后输出训练集 MAE（总体及完美/替位/空位），写入 train_diag.csv。

用法（与 strat_analysis.py 放在同一目录）
----
  python FiLM_strat.py --data cp2k_gnn_data.json
  python FiLM_strat.py --split-seeds 42 43 44 45 46 --model-seeds 3
  python FiLM_strat.py --legacy --model-seeds 1 --configs Gate FiLM FiLM_noQ
  python FiLM_strat.py --quick
"""
import argparse
import json
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool, LayerNorm, Linear
from torch_geometric.utils import scatter
from ase import Atoms
from ase.neighborlist import neighbor_list as ase_neighbor_list

import strat_analysis as SA

# ============================================================
# 0. 参数
# ============================================================
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="cp2k_gnn_data.json")
ap.add_argument("--out", default="strat_out")
ap.add_argument("--split-seeds", type=int, nargs="+", default=[42])
ap.add_argument("--model-seeds", type=int, default=3)
ap.add_argument("--configs", nargs="+", default=None)
ap.add_argument("--ref", default=None, help="配对差异的参照配置（默认 FiLM，若不在则取第一个）")
ap.add_argument("--suite", choices=["elem", "cond", "all"], default="elem",
                help="elem=元素编码梯子（默认）; cond=条件融合对照; all=全部")
ap.add_argument("--val-frac", type=float, default=0.2, help="验证集占训练集材料数的比例")
ap.add_argument("--epochs", type=int, default=80, help="最大训练轮数（原脚本 80）")
ap.add_argument("--patience", type=int, default=25, help="早停耐心（原脚本 25）")
ap.add_argument("--legacy", action="store_true", help="复现 FiLM_exp.py 协议（测试集选 epoch）")
ap.add_argument("--quick", action="store_true", help="每次只训练 3 个 epoch，用于冒烟测试")
args = ap.parse_args()

DATA_PATH = Path(args.data)
OUT_DIR = Path(args.out)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HIDDEN_DIM = 96
NUM_HEADS = 4
BATCH_SIZE = 8
MAX_EPOCHS = 3 if args.quick else args.epochs
LR = 1e-3
WEIGHT_DECAY = 1e-5
CUTOFF = 6.0
RANDOM_SEED = 42
VACANCY_MATCH_DIST = 1.8
PATIENCE = args.patience
K_NEIGHBOR_POOL = True
SELECT = "test" if args.legacy else "val"

# 条件向量通道: 0=charge 1=multiplicity 2=ΔN_elec 3=n_atoms 4=density
EMB_DIM = 16
ALL_CONFIGS = OrderedDict([
    ("NoCond",        dict(fusion="none", cols=[])),
    ("Gate",          dict(fusion="gate", cols=[0, 1, 2, 3, 4])),
    ("FiLM",          dict(fusion="film", cols=[0, 1, 2, 3, 4])),
    ("FiLM_noQ",      dict(fusion="film", cols=[0, 1, 2, 3, 4], zero_cols=[0])),
    ("FiLM_elec3",    dict(fusion="film", cols=[0, 1, 2])),
    ("FiLM_q",        dict(fusion="film", cols=[0])),
    ("FiLM_struct2",  dict(fusion="film", cols=[3, 4])),
    # ---- 元素编码梯子 ----
    ("L1_emb",        dict(fusion="none", cols=[], emb=True)),
    ("L2_ref0",       dict(fusion="none", cols=[], ref="zeros")),
    ("L2_refLS",      dict(fusion="none", cols=[], ref="lstsq")),
    ("L12_emb_refLS", dict(fusion="none", cols=[], emb=True, ref="lstsq")),
    ("FiLM_q_refLS",  dict(fusion="film", cols=[0], ref="lstsq")),
])
SUITES = {
    "elem": ["NoCond", "L1_emb", "L2_ref0", "L2_refLS", "L12_emb_refLS",
             "FiLM_q", "FiLM_q_refLS"],
    "cond": ["NoCond", "Gate", "FiLM", "FiLM_noQ", "FiLM_elec3", "FiLM_q", "FiLM_struct2"],
    "all": list(ALL_CONFIGS),
}
names = args.configs if args.configs else SUITES[args.suite]
CONFIGS = OrderedDict((k, ALL_CONFIGS[k]) for k in names)
if args.ref is None or args.ref not in CONFIGS:
    args.ref = "FiLM" if "FiLM" in CONFIGS else list(CONFIGS)[0]

# ============================================================
# 1-2. 元素先验与几何辅助（与 FiLM_exp.py 第 100-191 行逐字一致）
# ============================================================
ELEMENT_PRIOR = {
    "H":  (1,  2.20,  31, 1, 0, 0, 1),
    "C":  (6,  2.55,  76, 4, 0, 0, 4),
    "N":  (7,  3.04,  71, 5, 0, 0, 5),
    "O":  (8,  3.44,  66, 6, 0, 0, 6),
    "S":  (16, 2.58, 105, 6, 0, 0, 6),
    "Ca": (20, 1.00, 176, 2, 1, 0, 10),
    "Ti": (22, 1.54, 160, 4, 1, 2, 12),
    "V":  (23, 1.63, 153, 5, 1, 3, 13),
    "Cr": (24, 1.66, 139, 6, 1, 5, 14),
    "Fe": (26, 1.83, 132, 8, 1, 6, 16),
    "Zn": (30, 1.65, 122, 2, 1, 10, 12),
    "Sr": (38, 0.95, 195, 2, 1, 0, 10),
    "Y":  (39, 1.22, 190, 3, 1, 1, 11),
    "Nb": (41, 1.60, 164, 5, 1, 4, 13),
    "Mo": (42, 2.16, 154, 6, 1, 5, 14),
    "Sn": (50, 1.96, 140, 4, 1, 10, 14),
    "Ba": (56, 0.89, 215, 2, 1, 0, 10),
    "La": (57, 1.10, 195, 3, 1, 1, 11),
    "Hf": (72, 1.30, 175, 4, 1, 2, 12),
    "Ta": (73, 1.50, 170, 5, 1, 3, 13),
    "W":  (74, 2.36, 162, 6, 1, 4, 14),
    "Pb": (82, 2.33, 146, 4, 1, 10, 14),
    "Bi": (83, 2.02, 148, 5, 1, 10, 15),
}

def get_prior(element):
    t = ELEMENT_PRIOR.get(element, (0, 0.0, 0.0, 0, 0, 0, 0))
    return np.array(t, dtype=np.float32)

# ============================================================
# 2. Geometry helpers
# ============================================================
def structure_to_ase(structure):
    symbols = [a["element"] for a in structure["atoms"]]
    positions = [[a["x"], a["y"], a["z"]] for a in structure["atoms"]]
    cell = structure.get("lattice_vectors")
    return Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)

def mic_distance(pos_i, pos_j, cell):
    delta = np.asarray(pos_i, dtype=float) - np.asarray(pos_j, dtype=float)
    if cell is not None:
        try:
            inv = np.linalg.inv(np.asarray(cell, dtype=float))
            frac = delta @ inv.T
            frac -= np.round(frac)
            delta = frac @ np.asarray(cell, dtype=float)
        except np.linalg.LinAlgError:
            pass
    return float(np.linalg.norm(delta))

def find_vacancy_index_in_pristine(pristine_struct, defect_struct, max_dist=VACANCY_MATCH_DIST):
    if pristine_struct is None or defect_struct is None:
        return None
    p_atoms = structure_to_ase(pristine_struct)
    d_atoms = structure_to_ase(defect_struct)
    p_pos = p_atoms.get_positions()
    d_pos = d_atoms.get_positions()
    p_sym = p_atoms.get_chemical_symbols()
    d_sym = d_atoms.get_chemical_symbols()
    d_cell = d_atoms.cell.array if d_atoms.cell is not None else None
    if len(p_pos) != len(d_pos) + 1:
        return None
    used_p = set()
    for j in range(len(d_pos)):
        best_i, best_d = None, 1e9
        for i in range(len(p_pos)):
            if i in used_p or p_sym[i] != d_sym[j]:
                continue
            dist = mic_distance(d_pos[j], p_pos[i], d_cell)
            if dist < best_d:
                best_d, best_i = dist, i
        if best_i is not None and best_d < max_dist:
            used_p.add(best_i)
    unmatched = [i for i in range(len(p_pos)) if i not in used_p]
    if len(unmatched) != 1:
        return None
    return unmatched[0]

def find_defect_atom_index(structure, dopant):
    if dopant is None:
        return None
    for i, a in enumerate(structure["atoms"]):
        if a["element"] == dopant:
            return i
    return None

def parse_dopant_from_type(defect_type: str):
    if not defect_type.startswith("substitutional_"):
        return None
    part = defect_type.replace("substitutional_", "").split("_")[0]
    return part.capitalize() if len(part) <= 2 else part[:1].upper() + part[1:].lower()

# ============================================================
# 3. 数据读取（与 FiLM_exp.py 一致）
# ============================================================
with open(DATA_PATH, "r", encoding="utf-8") as f:
    raw = json.load(f)

samples = []
for mp_id, system in raw["systems"].items():
    pristine_struct = None
    if system.get("pristine") and system["pristine"].get("has_structure"):
        p = system["pristine"]
        pristine_struct = p["structure"]
        samples.append({
            "id": f"{mp_id}_pristine", "mp_id": mp_id, "energy_diff": 0.0,
            "structure": p["structure"], "pristine_structure": None,
            "charge": p.get("inp_charge", 0),
            "multiplicity": p.get("inp_multiplicity", 1),
            "n_elec_s1": p.get("n_electrons_spin1"),
            "n_elec_s2": p.get("n_electrons_spin2"),
            "defect_type": "pristine", "dopant": None, "use_host_graph": False,
        })
    for d in system.get("defects", []):
        if not d.get("has_structure"):
            continue
        dtype = d["defect_type"]
        is_vac = dtype.startswith("vacancy_")
        samples.append({
            "id": f"{mp_id}_{dtype}_q{d.get('charge_from_name', '')}",
            "mp_id": mp_id,
            "energy_diff": d.get("energy_diff_ev", d.get("energy_ev", 0.0)),
            "structure": d["structure"], "pristine_structure": pristine_struct,
            "charge": d.get("inp_charge", 0),
            "multiplicity": d.get("inp_multiplicity", 1),
            "n_elec_s1": d.get("n_electrons_spin1"),
            "n_elec_s2": d.get("n_electrons_spin2"),
            "defect_type": dtype, "dopant": parse_dopant_from_type(dtype),
            "use_host_graph": is_vac,
        })

# 元素词表（用于元素嵌入与参考能头）
ELEM_LIST = sorted({a["element"] for s_ in samples
                    for st_ in (s_["structure"], s_.get("pristine_structure")) if st_
                    for a in st_["atoms"]})
ELEM_IDX = {e: i for i, e in enumerate(ELEM_LIST)}
N_ELEM = len(ELEM_LIST)
print("Elements:", ELEM_LIST)

# ============================================================
# 4. 图构建（与 FiLM_exp.py 一致，仅去掉 zero_charge 与 pos；新增 z 与 dn）
# ============================================================
def atoms_to_graph(sample, cutoff=CUTOFF):
    use_host = sample.get("use_host_graph", False)
    if use_host and sample.get("pristine_structure") is not None:
        structure = sample["pristine_structure"]
        site_idx = find_vacancy_index_in_pristine(
            sample["pristine_structure"], sample["structure"])
        use_site = site_idx is not None
    else:
        structure = sample["structure"]
        site_idx = None
        use_site = False
        if sample["defect_type"].startswith("substitutional_"):
            site_idx = find_defect_atom_index(structure, sample["dopant"])
            use_site = False

    atoms = structure_to_ase(structure)
    n_atoms = len(atoms)

    node_feats = []
    for i, a in enumerate(structure["atoms"]):
        prior = get_prior(a["element"])
        is_def = 1.0 if (site_idx is not None and i == site_idx) else 0.0
        node_feats.append(np.concatenate([prior, [is_def]]))
    x = torch.tensor(np.array(node_feats), dtype=torch.float)

    i_idx, j_idx, d = ase_neighbor_list("ijd", atoms, cutoff)
    if len(i_idx) == 0:
        raise ValueError("no neighbors")
    edge_index = torch.tensor(np.array([i_idx, j_idx]), dtype=torch.long)
    dist = torch.tensor(d, dtype=torch.float).unsqueeze(1)
    rbf_centers = torch.linspace(0, cutoff, 20)
    edge_attr = torch.exp(-((dist - rbf_centers) ** 2) / (2 * 0.5 ** 2))
    edge_attr = torch.cat([edge_attr, dist / cutoff], dim=1)

    vol = float(atoms.get_volume()) if atoms.get_volume() > 0 else 1.0
    density = n_atoms / vol
    charge = float(sample.get("charge", 0))
    multiplicity = float(sample.get("multiplicity", 1))
    s1, s2 = sample.get("n_elec_s1"), sample.get("n_elec_s2")
    delta_elec = float(abs(s1 - s2)) if (s1 is not None and s2 is not None) else 0.0
    cond = np.array([charge, multiplicity, delta_elec, n_atoms, density], dtype=np.float32)

    z = torch.tensor([ELEM_IDX[a["element"]] for a in structure["atoms"]], dtype=torch.long)
    dn_vec = np.zeros(N_ELEM, dtype=np.float32)
    for e_, n_ in SA.comp_delta(sample).items():
        dn_vec[ELEM_IDX[e_]] = n_

    return Data(
        x=x, edge_index=edge_index, edge_attr=edge_attr,
        z=z, dn=torch.tensor(dn_vec).unsqueeze(0),
        y=torch.tensor([sample["energy_diff"]], dtype=torch.float),
        global_feat=torch.tensor(cond, dtype=torch.float).unsqueeze(0),
        defect_idx=torch.tensor(site_idx if site_idx is not None else -1, dtype=torch.long),
        use_site_readout=torch.tensor(1 if use_site else 0, dtype=torch.long),
    )

print(f"Device: {DEVICE} | select epoch on: {SELECT}")
print(f"Total raw samples: {len(samples)}")
graph_list, kept_samples, meta = [], [], []
for s in samples:
    try:
        g = atoms_to_graph(s)
    except Exception as e:
        print(f"  skip {s['id']}: {e}")
        continue
    g.gid = torch.tensor([len(graph_list)], dtype=torch.long)
    dt = s["defect_type"]
    cat = ("pristine" if dt == "pristine" else
           "vacancy" if dt.startswith("vacancy_") else
           "substitutional" if dt.startswith("substitutional_") else "other")
    c = g.global_feat[0]
    meta.append({
        "mp_id": s["mp_id"], "defect_type": dt, "category": cat,
        "charge": float(c[0]), "multiplicity": float(c[1]), "delta_elec": float(c[2]),
        "use_site": bool(int(g.use_site_readout)),
    })
    graph_list.append(g)
    kept_samples.append(s)
targets = np.array([s["energy_diff"] for s in kept_samples], dtype=float)
groups = np.array([s["mp_id"] for s in kept_samples])
print(f"Graphs built: {len(graph_list)} | materials: {len(set(groups))} | "
      f"vacancy site-readout: {sum(m['use_site'] for m in meta)}")
print(f"Target dE: mean={targets.mean():.1f} eV, std={targets.std():.1f} eV")

# ============================================================
# 5. 模型（SiteReadoutNet 与 FiLM_exp.py 一致；新增 none 融合与条件通道选择）
# ============================================================
class SiteReadoutNet(nn.Module):
    def __init__(self, node_in_dim=8, edge_in_dim=21, cols=(0, 1, 2, 3, 4), zero_cols=(),
                 hidden_dim=96, num_heads=4, fusion_mode="film", k_neighbor_pool=True,
                 use_emb=False, n_elem=1, emb_dim=16, use_ref=False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode
        self.k_neighbor_pool = k_neighbor_pool
        half = hidden_dim // 2
        self.register_buffer("cols", torch.tensor(list(cols), dtype=torch.long))
        self.register_buffer("cmask", torch.tensor(
            [0.0 if c in zero_cols else 1.0 for c in cols], dtype=torch.float))
        cond_dim = len(cols)

        self.elem_emb = nn.Embedding(n_elem, emb_dim) if use_emb else None
        node_in = node_in_dim + (emb_dim if use_emb else 0)
        self.node_encoder = nn.Sequential(
            Linear(node_in, hidden_dim), LayerNorm(hidden_dim), nn.ReLU(),
            Linear(hidden_dim, hidden_dim))
        self.edge_encoder = nn.Sequential(
            Linear(edge_in_dim, hidden_dim), nn.ReLU(), Linear(hidden_dim, hidden_dim))
        self.gat1 = GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                              concat=True, edge_dim=hidden_dim, dropout=0.1)
        self.norm1 = LayerNorm(hidden_dim)
        self.gat2 = GATv2Conv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                              concat=True, edge_dim=hidden_dim, dropout=0.1)
        self.norm2 = LayerNorm(hidden_dim)
        self.gat3 = GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=False,
                              edge_dim=hidden_dim, dropout=0.1)
        self.norm3 = LayerNorm(hidden_dim)

        if fusion_mode != "none":
            self.cond_encoder = nn.Sequential(
                Linear(cond_dim, half), nn.ReLU(), nn.Dropout(0.1),
                Linear(half, half), LayerNorm(half))

        site_in = hidden_dim * 2 if k_neighbor_pool else hidden_dim
        self.site_proj = Linear(site_in, half)
        self.graph_proj = Linear(hidden_dim * 2, half)

        if fusion_mode == "gate":
            self.fusion_gate = nn.Sequential(Linear(hidden_dim, half), nn.Sigmoid())
        elif fusion_mode == "film":
            self.film_generator = nn.Sequential(
                Linear(half, half), nn.ReLU(), Linear(half, half * 2))
            nn.init.zeros_(self.film_generator[-1].weight)
            nn.init.zeros_(self.film_generator[-1].bias)
        elif fusion_mode != "none":
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        self.output_layer = nn.Sequential(
            Linear(half, half), nn.ReLU(), nn.Dropout(0.2), Linear(half, 1))

        # 逐元素参考能头：ΔE_ref = Σ_i Δn_i·ε_i + b（标准化目标单位）
        self.use_ref = use_ref
        if use_ref:
            self.eps = nn.Parameter(torch.zeros(n_elem))
            self.ref_bias = nn.Parameter(torch.zeros(1))

    def _site_or_pool(self, h, edge_index, batch, defect_idx, use_site, num_graphs):
        g_mean = global_mean_pool(h, batch)
        g_max = global_max_pool(h, batch)
        graph_vec = self.graph_proj(torch.cat([g_mean, g_max], dim=-1))

        counts = scatter(torch.ones_like(batch), batch, dim=0, dim_size=num_graphs, reduce="sum")
        offsets = torch.cumsum(counts, dim=0) - counts
        site_list = []
        for b in range(num_graphs):
            di = int(defect_idx[b].item())
            if use_site[b] == 1 and di >= 0:
                global_i = offsets[b] + di
                v = h[global_i]
                if self.k_neighbor_pool:
                    src, dst = edge_index
                    e_mask = (batch[src] == b) & (dst == global_i)
                    neigh = src[e_mask]
                    v_nb = h[neigh].mean(dim=0) if neigh.numel() > 0 else torch.zeros_like(v)
                    v = torch.cat([v, v_nb], dim=-1)
                site_list.append(v)
            else:
                dim = self.hidden_dim * 2 if self.k_neighbor_pool else self.hidden_dim
                site_list.append(torch.zeros(dim, device=h.device))
        site_vec = self.site_proj(torch.stack(site_list, dim=0))
        use_f = use_site.float().unsqueeze(-1)
        return use_f * site_vec + (1.0 - use_f) * graph_vec

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr
        num_graphs = int(batch.max().item()) + 1

        if self.elem_emb is not None:
            x = torch.cat([x, self.elem_emb(data.z)], dim=-1)
        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)
        x1 = F.relu(self.norm1(self.gat1(x, edge_index, edge_attr=edge_attr)))
        x2 = F.relu(self.norm2(self.gat2(x1, edge_index, edge_attr=edge_attr)) + x1)
        x3 = F.relu(self.norm3(self.gat3(x2, edge_index, edge_attr=edge_attr)) + x2)

        local = self._site_or_pool(
            x3, edge_index, batch, data.defect_idx, data.use_site_readout, num_graphs)

        if self.fusion_mode == "none":
            fused = local
        else:
            cond = data.global_feat[:, self.cols] * self.cmask
            cond_enc = self.cond_encoder(cond)
            if self.fusion_mode == "gate":
                gate = self.fusion_gate(torch.cat([local, cond_enc], dim=1))
                fused = gate * local + (1.0 - gate) * cond_enc
            else:
                gamma, beta = self.film_generator(cond_enc).chunk(2, dim=-1)
                gamma = 1.0 + torch.tanh(gamma)
                fused = gamma * local + beta
        out = self.output_layer(fused).squeeze(-1)
        if self.use_ref:
            out = out + data.dn @ self.eps + self.ref_bias
        return out

# ============================================================
# 6. 划分 / 标准化 / 训练
# ============================================================
def split_indices(split_seed):
    idx = np.arange(len(groups))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=split_seed)
    tr, te = next(gss.split(idx, groups=groups))
    tr, te = list(tr), list(te)
    if SELECT == "test":
        return tr, [], te
    ug = np.unique(groups[tr])
    if len(ug) < 3 or args.val_frac <= 0:
        raise RuntimeError("训练集材料过少，无法再切出验证集；请改用 --legacy 或减小 --val-frac")
    n_val = max(1, int(round(args.val_frac * len(ug))))

    def _delta_elems(ix):
        out = set()
        for i in ix:
            out |= {e for e, n in SA.comp_delta(kept_samples[i]).items() if n != 0}
        return out

    # 覆盖感知的验证集划分：要求拟合集覆盖 验证集∪测试集 中所有出现成分变化的元素
    # （否则参考能头里该元素的 ε 学不到，见 report_1 中 Hf 空位的 ~1350 eV 误差）。
    # k=0 与旧版划分相同；仅当覆盖不足时才换验证集材料。
    need_te = _delta_elems(te)
    best = None
    for k in range(300):
        g2 = GroupShuffleSplit(n_splits=1, test_size=n_val, random_state=split_seed + 1000 + k)
        a, b = next(g2.split(np.arange(len(tr)), groups=groups[tr]))
        fit_, val_ = [tr[i] for i in a], [tr[i] for i in b]
        missing = (_delta_elems(val_) | need_te) - _delta_elems(fit_)
        if best is None or len(missing) < len(best[2]):
            best = (fit_, val_, missing, k)
        if not missing:
            break
    fit_, val_, missing, k_used = best
    print(f"    coverage(Δn≠0 元素): fit={sorted(_delta_elems(fit_))} | val={sorted(_delta_elems(val_))} "
          f"| test={sorted(need_te)} | val 重抽次数={k_used}")
    if missing:
        print(f"    !! 警告：拟合集缺少元素 {sorted(missing)} 的成分变化样本，参考能头对其无能为力")
    return fit_, val_, te


def standardize(all_train_idx):
    stat_idx = list(range(len(graph_list))) if args.legacy else list(all_train_idx)
    ty = np.array([graph_list[i].y.item() for i in all_train_idx])
    y_mean, y_std = float(ty.mean()), float(ty.std()) + 1e-8
    xs = torch.cat([graph_list[i].x for i in stat_idx], dim=0)
    gfs = torch.cat([graph_list[i].global_feat for i in stat_idx], dim=0)
    x_mean, x_std = xs.mean(0, keepdim=True), xs.std(0, keepdim=True) + 1e-8
    gf_mean, gf_std = gfs.mean(0, keepdim=True), gfs.std(0, keepdim=True) + 1e-8
    out = []
    for g in graph_list:
        h = g.clone()
        h.y = (g.y - y_mean) / y_std
        h.x = (g.x - x_mean) / x_std
        h.global_feat = (g.global_feat - gf_mean) / gf_std
        out.append(h)
    return out, y_mean, y_std


@torch.no_grad()
def predict(model, loader, y_mean, y_std):
    model.eval()
    P, T, G = [], [], []
    for b in loader:
        b = b.to(DEVICE)
        P.append(model(b).cpu().numpy())
        T.append(b.y.view(-1).cpu().numpy())
        G.append(b.gid.view(-1).cpu().numpy())
    return (np.concatenate(P) * y_std + y_mean,
            np.concatenate(T) * y_std + y_mean, np.concatenate(G))


def run_once(cfg, gstd, y_mean, y_std, fit_idx, mon_idx, te_idx, model_seed):
    torch.manual_seed(RANDOM_SEED + model_seed)
    np.random.seed(RANDOM_SEED + model_seed)
    tr_loader = DataLoader([gstd[i] for i in fit_idx], batch_size=BATCH_SIZE, shuffle=True)
    mon_loader = DataLoader([gstd[i] for i in mon_idx], batch_size=BATCH_SIZE)
    te_loader = DataLoader([gstd[i] for i in te_idx], batch_size=BATCH_SIZE)

    ref = cfg.get("ref")  # None | "zeros" | "lstsq"
    model = SiteReadoutNet(
        cols=cfg["cols"], zero_cols=cfg.get("zero_cols", []),
        hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS,
        fusion_mode=cfg["fusion"], k_neighbor_pool=K_NEIGHBOR_POOL,
        use_emb=cfg.get("emb", False), n_elem=N_ELEM, emb_dim=EMB_DIM,
        use_ref=ref is not None).to(DEVICE)
    if ref == "lstsq":
        Dn = np.stack([gstd[i].dn[0].numpy().astype(float) for i in fit_idx])
        yy = np.array([gstd[i].y.item() for i in fit_idx], dtype=float)
        A = np.concatenate([Dn, np.ones((len(fit_idx), 1))], axis=1)
        w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ yy)
        with torch.no_grad():
            model.eps.copy_(torch.tensor(w[:-1], dtype=torch.float))
            model.ref_bias.copy_(torch.tensor(w[-1:], dtype=torch.float))
    ref_params = [p_ for n_, p_ in model.named_parameters() if n_ in ("eps", "ref_bias")]
    base_params = [p_ for n_, p_ in model.named_parameters() if n_ not in ("eps", "ref_bias")]
    pgroups = [{"params": base_params, "lr": LR, "weight_decay": WEIGHT_DECAY}]
    if ref_params:
        pgroups.append({"params": ref_params, "lr": 1e-2 if ref == "zeros" else 1e-3,
                        "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgroups)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=12, factor=0.5)

    best, best_state, best_ep, wait = float("inf"), None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in tr_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(model(batch), batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p, t, _ = predict(model, mon_loader, y_mean, y_std)
        mae = float(np.mean(np.abs(p - t)))
        sched.step(mae)
        if mae < best - 1e-6:
            best, best_ep, wait = mae, epoch, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    p, t, g = predict(model, te_loader, y_mean, y_std)
    fit_loader = DataLoader([gstd[i] for i in fit_idx], batch_size=BATCH_SIZE)
    ptr, ttr, gtr = predict(model, fit_loader, y_mean, y_std)
    cats = np.array([meta[int(k)]["category"] for k in gtr])
    diag = {"train_mae": float(np.mean(np.abs(ptr - ttr)))}
    for c_ in ("pristine", "substitutional", "vacancy"):
        m_ = cats == c_
        diag["train_mae_" + c_] = float(np.mean(np.abs(ptr[m_] - ttr[m_]))) if m_.any() else float("nan")
    return {"preds": p, "trues": t, "gids": g, "best_epoch": best_ep,
            "monitor_mae": best, **diag}

# ============================================================
# 7. 主循环
# ============================================================
runs, baseline_rows, diag_rows = [], [], []
t0 = time.time()
for ss in args.split_seeds:
    fit_idx, val_idx, te_idx = split_indices(ss)
    all_train = fit_idx + val_idx
    mon_idx = te_idx if SELECT == "test" else val_idx
    gstd, y_mean, y_std = standardize(all_train)
    te_mats = sorted(set(groups[te_idx]))
    print(f"\n=== split_seed={ss}: fit={len(fit_idx)} val={len(val_idx)} test={len(te_idx)} | "
          f"test materials={te_mats}")
    b = SA.baselines(kept_samples, targets, all_train, te_idx)
    baseline_rows.append({"split_seed": ss, **{k: round(v, 3) for k, v in b.items()}})
    print(f"    baseline: train-mean MAE={b['train_mean_mae']:.1f} | "
          f"element-linear MAE={b['elem_linear_mae']:.1f} | "
          f"test samples with unseen element={b['test_samples_with_unseen_element_frac']:.0%}")
    for ms_ in range(args.model_seeds):
        for name, cfg in CONFIGS.items():
            r = run_once(cfg, gstd, y_mean, y_std, fit_idx, mon_idx, te_idx, ms_)
            r.update(split_seed=ss, model_seed=ms_, config=name)
            runs.append(r)
            mae = float(np.mean(np.abs(r["preds"] - r["trues"])))
            diag_rows.append({"split_seed": ss, "model_seed": ms_, "config": name,
                              "train_mae": round(r["train_mae"], 2),
                              "train_pristine": round(r["train_mae_pristine"], 2),
                              "train_subst": round(r["train_mae_substitutional"], 2),
                              "train_vacancy": round(r["train_mae_vacancy"], 2),
                              "monitor_mae": round(r["monitor_mae"], 2),
                              "test_mae": round(mae, 2), "best_epoch": r["best_epoch"]})
            print(f"  [{(time.time()-t0)/60:5.1f} min] split={ss} seed={ms_} {name:14s} "
                  f"train MAE={r['train_mae']:7.2f} | "
                  f"{'val' if SELECT=='val' else 'test'} MAE={r['monitor_mae']:7.2f} | "
                  f"test MAE={mae:8.2f} eV | best epoch={r['best_epoch']:3d}")

# ============================================================
# 8. 汇总输出
# ============================================================
cfg_names = list(CONFIGS)
overall = SA.summarize_overall(runs, cfg_names)
strata_rows, cache = SA.summarize_strata(runs, meta, cfg_names)
paired_rows = SA.summarize_paired(runs, cache, cfg_names, args.ref)
decomp_rows = SA.summarize_decomposition(runs, meta, cfg_names)
diag_summary = []
for c_ in cfg_names:
    rs_ = [d_ for d_ in diag_rows if d_["config"] == c_]
    if rs_:
        diag_summary.append({"config": c_, **{k_: round(float(np.mean([d_[k_] for d_ in rs_])), 2)
                             for k_ in ("train_mae", "train_pristine", "train_subst",
                                        "train_vacancy", "monitor_mae", "test_mae")}})

long_rows = []
for r in runs:
    for p, t, g in zip(r["preds"], r["trues"], r["gids"]):
        m = meta[int(g)]
        long_rows.append({
            "split_seed": r["split_seed"], "model_seed": r["model_seed"], "config": r["config"],
            "sample_id": kept_samples[int(g)]["id"], "mp_id": m["mp_id"],
            "defect_type": m["defect_type"], "category": m["category"],
            "charge": m["charge"], "multiplicity": m["multiplicity"],
            "delta_elec": m["delta_elec"], "readout": "site" if m["use_site"] else "global_pool",
            "dE_true_eV": round(float(t), 4), "dE_pred_eV": round(float(p), 4),
            "abs_err_eV": round(abs(float(p) - float(t)), 4)})
SA.write_csv(OUT_DIR / "runs_long.csv", long_rows)
SA.write_csv(OUT_DIR / "summary_overall.csv", overall)
SA.write_csv(OUT_DIR / "summary_strata.csv", strata_rows)
SA.write_csv(OUT_DIR / "paired_vs_ref.csv", paired_rows)
SA.write_csv(OUT_DIR / "baselines.csv", baseline_rows)
SA.write_csv(OUT_DIR / "train_diag.csv", diag_rows)
SA.write_csv(OUT_DIR / "decomposition.csv", decomp_rows)
with open(OUT_DIR / "run_config.json", "w", encoding="utf-8") as f:
    json.dump({"args": vars(args), "select_on": SELECT, "n_graphs": len(graph_list),
               "configs": {k: v for k, v in CONFIGS.items()}}, f, ensure_ascii=False, indent=2)

report = []
report.append(f"协议: 选 epoch 依据={SELECT}; 划分种子={args.split_seeds}; 模型种子数={args.model_seeds}")
report.append("标签: ΔE = E_缺陷 − E_完美 (eV)，CP2K/PBE(+U: Ti,W)，单点，无化学势/电荷修正\n")
report.append(SA.fmt_table(overall, ["config", "n_runs", "mae_mean", "mae_std", "rmse_mean",
                                     "r2_mean", "best_epoch_mean"],
                           "【总体，测试集 MAE (eV)，跨所有 run 的均值/标准差】"))
report.append("\n" + SA.fmt_table(baseline_rows, list(baseline_rows[0].keys()), "【非神经网络基线】"))
report.append("\n" + SA.fmt_table(diag_summary, list(diag_summary[0].keys()),
              "【训练误差日志（eV，跨 run 均值）：训练 vs 验证 vs 测试，判断欠拟合/过拟合】"))
report.append("\n" + SA.fmt_table(decomp_rows, list(decomp_rows[0].keys()),
              "【误差分解（不含完美晶体）：offset=元素层面整体偏移；within=系列内残差；q_slope=电荷斜率（真值应为负）】"))
for st in SA.CONSOLE_STRATIFIERS[1:]:
    rows = [r for r in strata_rows if r["stratifier"] == st]
    report.append("\n" + SA.fmt_table(rows, ["stratum", "config", "n_runs_present", "mae_mean",
                                             "mae_std", "n_test_mean"], f"【分层 MAE：{st}】"))
    prow = [r for r in paired_rows if r["stratifier"] == st]
    if prow:
        report.append("\n" + SA.fmt_table(prow, ["stratum", "config", "n_pairs",
                      "dMAE_mean(config-ref)", "dMAE_std", "frac_config_better", "n_test_mean"],
                      f"【配对差异（config − {args.ref}，负值=优于 {args.ref}）：{st}】"))
text = "\n".join(report)
print("\n" + text)
with open(OUT_DIR / "report.txt", "w", encoding="utf-8") as f:
    f.write(text)
print(f"\n输出目录: {OUT_DIR.resolve()}")
