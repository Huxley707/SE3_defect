#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recover usable fixed-geometry defect/pristine energy pairs from existing CP2K
inputs and outputs. This script is read-only with respect to source directories.

It does NOT run CP2K, regenerate structures, or claim full thermodynamic
formation energies. A recovered delta_E is only E(defect,q)-E(pristine,q=0)
for a validated rigid structural pair and matching core DFT settings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

try:
    from pymatgen.core import Lattice, Structure
except ImportError as exc:  # pragma: no cover - environment dependent
    raise SystemExit(
        "pymatgen is required to parse periodic structures. "
        "Install the project's dependencies before running this script."
    ) from exc


FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
ENERGY_HEADER_RE = re.compile(
    r"^\s*ENERGY\|\s+Total FORCE_EVAL.*?energy\b", re.IGNORECASE
)
ENERGY_VALUE_RE = re.compile(
    rf"\[a\.u\.\]\s*:\s*({FLOAT})", re.IGNORECASE
)
SCF_RE = re.compile(r"SCF run\s+(NOT\s+)?converged", re.IGNORECASE)
NAME_RE = re.compile(
    r"^(?P<material>.+)_(?P<kind>vacancy|substitutional|substitution|interstitial|pristine)"
    r"_(?P<species>.+)_q(?P<charge>[+-]?\d+)_(?P<shortid>[0-9a-fA-F]{8})$",
    re.IGNORECASE,
)


def _strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


def _section(text: str, name: str) -> str:
    """Return the body of a CP2K section, supporting nested sections."""
    lines = text.splitlines()
    start_re = re.compile(rf"^\s*&{re.escape(name)}(?:\s|$)", re.IGNORECASE)
    end_re = re.compile(rf"^\s*&END\s+{re.escape(name)}(?:\s|$)", re.IGNORECASE)
    start = None
    depth = 0
    body = []
    for line in lines:
        clean = _strip_comment(line)
        if start is None:
            if start_re.match(clean):
                start = True
                depth = 1
            continue
        if re.match(r"^\s*&[A-Z_]+(?:\s|$)", clean, re.IGNORECASE) and not re.match(
            r"^\s*&END\b", clean, re.IGNORECASE
        ):
            depth += 1
        if re.match(r"^\s*&END\b", clean, re.IGNORECASE):
            if end_re.match(clean):
                depth -= 1
                if depth == 0:
                    break
            else:
                depth -= 1
        body.append(clean)
    return "\n".join(body)


def _first_value(text: str, pattern: str, default=None):
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else default


def _parse_input_structure(text: str) -> Structure:
    cell = _section(text, "CELL")
    coord = _section(text, "COORD")
    if not cell or not coord:
        raise ValueError("missing &CELL or &COORD section")

    abc = re.search(
        rf"^\s*ABC\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})",
        cell, re.IGNORECASE | re.MULTILINE
    )
    angles = re.search(
        rf"^\s*ALPHA_BETA_GAMMA\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})",
        cell, re.IGNORECASE | re.MULTILINE
    )
    if abc:
        lengths = [float(x.replace("D", "E").replace("d", "e")) for x in abc.groups()]
        if angles:
            ang = [float(x.replace("D", "E").replace("d", "e")) for x in angles.groups()]
        else:
            ang = [90.0, 90.0, 90.0]
        lattice = Lattice.from_parameters(*lengths, *ang)
    else:
        vectors = {}
        for axis in ("A", "B", "C"):
            match = re.search(
                rf"^\s*{axis}\s+({FLOAT})\s+({FLOAT})\s+({FLOAT})",
                cell, re.IGNORECASE | re.MULTILINE
            )
            if match:
                vectors[axis] = [
                    float(x.replace("D", "E").replace("d", "e"))
                    for x in match.groups()
                ]
        if len(vectors) != 3:
            raise ValueError("unsupported &CELL format (expected ABC/angles or A/B/C)")
        lattice = Lattice([vectors["A"], vectors["B"], vectors["C"]])

    scaled = bool(re.search(r"^\s*SCALED(?:\s|$)", coord, re.IGNORECASE | re.MULTILINE))
    coords, species = [], []
    for line in coord.splitlines():
        clean = _strip_comment(line)
        if not clean or clean.startswith("&") or re.match(
            r"^(SCALED|UNIT|EACH|アイ)", clean, re.IGNORECASE
        ):
            continue
        parts = clean.split()
        if len(parts) < 4:
            continue
        symbol = parts[0]
        try:
            xyz = [float(x.replace("D", "E").replace("d", "e")) for x in parts[1:4]]
        except ValueError:
            continue
        species.append(symbol)
        coords.append(xyz)
    if not coords:
        raise ValueError("no atomic coordinates parsed from &COORD")
    return Structure(lattice, species, coords, coords_are_cartesian=not scaled)


def _parse_filename(path: Path) -> dict:
    match = NAME_RE.match(path.stem)
    if not match:
        return {
            "material": None, "kind": None, "species_tag": None,
            "charge": None, "short_id": None
        }
    data = match.groupdict()
    return {
        "material": data["material"],
        "kind": data["kind"].lower(),
        "species_tag": data["species"],
        "charge": int(data["charge"]),
        "short_id": data["shortid"].lower(),
    }


def _parse_input(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    meta = _parse_filename(path)
    global_section = _section(text, "GLOBAL")
    dft = _section(text, "DFT")
    project = _first_value(global_section, r"^\s*PROJECT\s+(\S+)")
    run_type = _first_value(global_section, r"^\s*RUN_TYPE\s+(\S+)")
    charge = _first_value(dft, r"^\s*CHARGE\s+([+-]?\d+)")
    if charge is not None:
        charge = int(charge)
    elif meta["charge"] is not None:
        charge = meta["charge"]

    structure = _parse_input_structure(text)
    filename_charge_mismatch = (
        meta["charge"] is not None and charge is not None and meta["charge"] != charge
    )
    # Compare only core numerical/functional settings. Spin and multiplicity
    # are recorded but deliberately not used as a ground-state assertion.
    kind_settings = {}
    for kind_match in re.finditer(
        r"&KIND\s+(\S+)(.*?)&END\s+KIND",
        text, re.IGNORECASE | re.DOTALL
    ):
        kind_name, kind_body = kind_match.groups()
        kind_settings[kind_name.upper()] = {
            "basis_set": _first_value(kind_body, r"^\s*BASIS_SET\s+(.+)$"),
            "potential": _first_value(kind_body, r"^\s*POTENTIAL\s+(.+)$"),
            "dft_plus_u_l": _first_value(kind_body, r"^\s*L\s+(\d+)"),
            "dft_plus_u": _first_value(kind_body, rf"^\s*U_MINUS_J\s+({FLOAT})"),
        }
    settings = {
        "run_type": run_type,
        "basis_set_file": _first_value(dft, r"^\s*BASIS_SET_FILE_NAME\s+(.+)$"),
        "potential_file": _first_value(dft, r"^\s*POTENTIAL_FILE_NAME\s+(.+)$"),
        "cutoff": _first_value(dft, rf"^\s*CUTOFF\s+({FLOAT})"),
        "rel_cutoff": _first_value(dft, rf"^\s*REL_CUTOFF\s+({FLOAT})"),
        "eps_default": _first_value(dft, rf"^\s*EPS_DEFAULT\s+({FLOAT})"),
        "eps_scf": _first_value(dft, rf"^\s*EPS_SCF\s+({FLOAT})"),
        "xc_functional": _first_value(dft, r"&XC_FUNCTIONAL\s+([A-Z0-9_+-]+)"),
        "multiplicity": _first_value(dft, r"^\s*MULTIPLICITY\s+(\d+)"),
        "uks": _first_value(dft, r"^\s*UNRESTRICTED_KOHN_SHAM\s+(\S+)"),
        "kind_settings": kind_settings,
    }
    signature_payload = {
        k: settings[k] for k in (
            "run_type", "basis_set_file", "potential_file", "cutoff",
            "rel_cutoff", "eps_default", "eps_scf", "xc_functional"
        )
    }
    settings_signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode()
    ).hexdigest()
    return {
        "input_path": str(path.resolve()),
        "input_name": path.name,
        "project": project,
        "material": meta["material"],
        "defect_type": meta["kind"],
        "species_tag": meta["species_tag"],
        "short_id": meta["short_id"],
        "charge": charge,
        "structure": structure,
        "settings": settings,
        "settings_signature": settings_signature,
        "filename_charge_mismatch": filename_charge_mismatch,
        "n_atoms": len(structure),
        "composition": {str(k): int(v) for k, v in structure.composition.get_el_amt_dict().items()},
    }


def _find_output(inp: dict, output_root: Path, output_index: dict) -> Tuple[Optional[Path], str]:
    path = Path(inp["input_path"])
    project = inp.get("project")
    exact_names = [
        path.name + ".output",
        path.name + ".out",
        path.stem + ".out",
        (project + ".out") if project else "",
        (project + ".output") if project else "",
    ]
    candidates = set()
    for name in exact_names:
        if name:
            candidates.update(output_index.get(name.lower(), []))
    if not candidates and project:
        token = project.lower()
        for basename, paths in output_index.items():
            if token in basename and (basename.endswith(".out") or basename.endswith(".output")):
                candidates.update(paths)
    if len(candidates) == 1:
        return next(iter(candidates)), "matched"
    if len(candidates) > 1:
        return None, "ambiguous_multiple_outputs"
    return None, "missing_output"


def _parse_output(path: Optional[Path]) -> dict:
    if path is None:
        return {
            "output_path": None, "success": False, "scf_converged": False,
            "normal_termination": False, "energy_Ha": None,
            "status": "missing_output"
        }
    last_scf = None
    last_energy = None
    normal_end = False
    awaiting_energy_value = False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                scf = SCF_RE.search(line)
                if scf:
                    last_scf = scf.group(1) is None

                # CP2K may print the ENERGY header and its [a.u.] value
                # on separate lines. Parse both the one-line and wrapped forms.
                if ENERGY_HEADER_RE.search(line):
                    awaiting_energy_value = True
                    energy = ENERGY_VALUE_RE.search(line)
                    if energy:
                        try:
                            last_energy = float(
                                energy.group(1).replace("D", "E").replace("d", "e")
                            )
                        except ValueError:
                            last_energy = None
                        awaiting_energy_value = False
                elif awaiting_energy_value:
                    energy = ENERGY_VALUE_RE.search(line)
                    if energy:
                        try:
                            last_energy = float(
                                energy.group(1).replace("D", "E").replace("d", "e")
                            )
                        except ValueError:
                            last_energy = None
                        awaiting_energy_value = False

                if "PROGRAM ENDED AT" in line.upper():
                    normal_end = True
    except OSError as exc:
        return {
            "output_path": str(path), "success": False, "scf_converged": False,
            "normal_termination": False, "energy_Ha": None,
            "status": "output_read_error: " + str(exc)
        }
    converged = last_scf is True
    # "PROGRAM STOPPED IN <directory>" is part of CP2K's normal footer;
    # PROGRAM ENDED AT is the positive normal-termination marker.
    normal = normal_end
    finite_energy = last_energy is not None and math.isfinite(last_energy)
    success = converged and normal and finite_energy
    reasons = []
    if last_scf is None:
        reasons.append("scf_status_missing")
    elif not converged:
        reasons.append("final_scf_not_converged")
    if not normal:
        reasons.append("normal_termination_not_confirmed")
    if not finite_energy:
        reasons.append("missing_or_nonfinite_energy")
    return {
        "output_path": str(path.resolve()),
        "success": success,
        "scf_converged": converged,
        "normal_termination": normal,
        # Retain a parsed finite energy for diagnostics even when another
        # validation gate fails. Pair construction still requires success=True.
        "energy_Ha": last_energy if finite_energy else None,
        "status": "valid" if success else ";".join(reasons),
    }


def _settings_compatible(pristine: dict, defect: dict) -> bool:
    """Compare global DFT settings and KIND settings for shared elements only.

    Vacancies and substitutions legitimately change the set of KIND blocks.
    A removed host element or added dopant must therefore not make the entire
    settings dictionaries unequal; settings for every shared element must
    still match exactly.
    """
    if pristine["settings_signature"] != defect["settings_signature"]:
        return False
    p_kinds = pristine.get("settings", {}).get("kind_settings", {})
    d_kinds = defect.get("settings", {}).get("kind_settings", {})
    shared = set(p_kinds) & set(d_kinds)
    if not shared:
        return False
    return all(p_kinds[element] == d_kinds[element] for element in shared)


def _periodic_match(pristine: Structure, defect: Structure, tol: float) -> dict:
    if not (pristine.lattice.matrix == defect.lattice.matrix).all():
        if not all(
            abs(float(pristine.lattice.matrix[i][j] - defect.lattice.matrix[i][j])) <= 1e-5
            for i in range(3) for j in range(3)
        ):
            return {"valid": False, "reason": "lattice_mismatch"}

    unmatched_p = set(range(len(pristine)))
    matched = []
    for di, dsite in enumerate(defect):
        candidates = []
        for pi in unmatched_p:
            distance = pristine.lattice.get_distance_and_image(
                pristine[pi].frac_coords, dsite.frac_coords
            )[0]
            if distance <= tol:
                candidates.append(pi)
        if len(candidates) != 1:
            return {
                "valid": False,
                "reason": f"defect_site_{di}_has_{len(candidates)}_periodic_matches"
            }
        pi = candidates[0]
        unmatched_p.remove(pi)
        matched.append((pi, di))

    unmatched_d = set(range(len(defect))) - {di for _, di in matched}
    changed = [
        (pi, di) for pi, di in matched
        if pristine[pi].species_string != defect[di].species_string
    ]
    kind = None
    if len(unmatched_p) == 1 and not unmatched_d and not changed:
        kind = "vacancy"
    elif not unmatched_p and len(unmatched_d) == 1 and not changed:
        kind = "interstitial"
    elif not unmatched_p and not unmatched_d and len(changed) == 1:
        kind = "substitution"
    else:
        return {
            "valid": False,
            "reason": (
                f"unsupported_pair_delta: removed={len(unmatched_p)}, "
                f"added={len(unmatched_d)}, substitutions={len(changed)}"
            )
        }
    return {
        "valid": True, "detected_kind": kind,
        "removed_species": (
            pristine[next(iter(unmatched_p))].species_string if unmatched_p else None
        ),
        "added_species": (
            defect[next(iter(unmatched_d))].species_string if unmatched_d else None
        ),
        "changed_species": (
            [pristine[pi].species_string, defect[di].species_string] if changed else None
        ),
    }


def _structure_fingerprint(structure: Structure, tol: float = 1e-5) -> str:
    lattice = [
        [round(float(x) / tol) for x in row] for row in structure.lattice.matrix
    ]
    sites = sorted(
        (site.species_string, *[round(float(x) / tol) for x in site.frac_coords])
        for site in structure
    )
    return hashlib.sha256(
        json.dumps({"lattice": lattice, "sites": sites}, sort_keys=True).encode()
    ).hexdigest()


def _serializable_record(record: dict) -> dict:
    result = {k: v for k, v in record.items() if k != "structure"}
    return result


def scan(inputs_root: Path, outputs_root: Path, output_dir: Path, tolerance: float) -> dict:
    inputs_root = inputs_root.resolve()
    outputs_root = outputs_root.resolve()
    output_dir = output_dir.resolve()
    if output_dir == inputs_root or inputs_root in output_dir.parents:
        raise ValueError("output-dir must not be inside the input directory")
    if output_dir == outputs_root or outputs_root in output_dir.parents:
        raise ValueError("output-dir must not be inside the output directory")

    input_files = sorted(inputs_root.rglob("*.inp"))
    output_files = [
        p for p in outputs_root.rglob("*")
        if p.is_file() and (
            p.name.lower().endswith(".out")
            or p.name.lower().endswith(".output")
            or p.name.lower().endswith(".inp.output")
        )
    ]
    output_index = defaultdict(list)
    for path in output_files:
        output_index[path.name.lower()].append(path)

    records, parse_errors = [], []
    for path in input_files:
        try:
            record = _parse_input(path)
            out_path, output_match_status = _find_output(record, outputs_root, output_index)
            output_result = _parse_output(out_path)
            record.update({
                "output_match_status": output_match_status,
                "output": output_result,
            })
            records.append(record)
        except Exception as exc:
            parse_errors.append({"input_path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    pristine_by_material = defaultdict(list)
    for rec in records:
        if rec.get("defect_type") == "pristine" and rec.get("charge") == 0:
            pristine_by_material[rec.get("material")].append(rec)

    pairs, unpaired = [], []
    for defect in records:
        kind = defect.get("defect_type")
        if not kind or kind == "pristine":
            continue
        candidates = pristine_by_material.get(defect.get("material"), [])
        passing = []
        rejected = []
        for pristine in candidates:
            geometry = _periodic_match(pristine["structure"], defect["structure"], tolerance)
            if not geometry["valid"]:
                rejected.append({"pristine_input": pristine["input_name"], "reason": geometry["reason"]})
                continue
            if kind in ("vacancy", "substitutional", "substitution", "interstitial"):
                expected = "substitution" if kind == "substitutional" else kind
                if geometry["detected_kind"] != expected:
                    rejected.append({
                        "pristine_input": pristine["input_name"],
                        "reason": f"defect_type_mismatch:{geometry['detected_kind']}!={expected}"
                    })
                    continue
                tag = defect.get("species_tag")
                observed = (
                    geometry.get("removed_species") if expected == "vacancy" else
                    geometry.get("added_species") if expected == "interstitial" else
                    (geometry.get("changed_species") or [None, None])[1]
                )
                if tag and observed and tag != observed:
                    rejected.append({
                        "pristine_input": pristine["input_name"],
                        "reason": f"defect_species_tag_mismatch:{observed}!={tag}"
                    })
                    continue
            if not _settings_compatible(pristine, defect):
                rejected.append({
                    "pristine_input": pristine["input_name"],
                    "reason": "global_or_shared_element_dft_settings_mismatch"
                })
                continue
            passing.append((pristine, geometry))

        if defect.get("filename_charge_mismatch"):
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "filename_charge_disagrees_with_input_charge",
            })
            continue
        if defect.get("settings", {}).get("run_type", "").upper() != "ENERGY":
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "run_type_is_not_confirmed_single_point_energy",
            })
            continue
        if not passing:
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "no_valid_pristine_candidate",
                "rejected_candidates": rejected,
            })
            continue

        # Collapse identical pristine geometries. If their converged energies
        # disagree, do not silently choose one.
        groups = defaultdict(list)
        for pristine, geometry in passing:
            groups[_structure_fingerprint(pristine["structure"])].append((pristine, geometry))
        if len(groups) != 1:
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "multiple_distinct_pristine_geometries_match",
                "candidate_inputs": [p["input_name"] for p, _ in passing],
            })
            continue

        equivalent = next(iter(groups.values()))
        valid_energy_refs = [
            (p, g) for p, g in equivalent if p["output"]["success"]
        ]
        if not defect["output"]["success"]:
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "defect_output_invalid",
                "output_status": defect["output"]["status"],
                "candidate_pristine_inputs": [p["input_name"] for p, _ in equivalent],
            })
            continue
        valid_energy_refs = [
            (p, g) for p, g in valid_energy_refs
            if p.get("settings", {}).get("run_type", "").upper() == "ENERGY"
            and not p.get("filename_charge_mismatch")
        ]
        if not valid_energy_refs:
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "all_matching_pristine_outputs_invalid",
                "candidate_pristine_inputs": [p["input_name"] for p, _ in equivalent],
            })
            continue

        energies = [p["output"]["energy_Ha"] for p, _ in valid_energy_refs]
        if max(energies) - min(energies) > 1e-6:
            unpaired.append({
                "defect_input": defect["input_name"],
                "material": defect.get("material"),
                "charge": defect.get("charge"),
                "reason": "duplicate_pristine_energies_disagree",
                "candidate_pristine_inputs": [p["input_name"] for p, _ in valid_energy_refs],
                "candidate_pristine_energies_Ha": energies,
            })
            continue

        pristine, geometry = sorted(valid_energy_refs, key=lambda x: x[0]["input_name"])[0]
        delta_e = defect["output"]["energy_Ha"] - pristine["output"]["energy_Ha"]
        pairs.append({
            "material": defect.get("material"),
            "defect_type": geometry["detected_kind"],
            "defect_input": defect["input_name"],
            "defect_output": defect["output"]["output_path"],
            "defect_charge": defect.get("charge"),
            "defect_energy_Ha": defect["output"]["energy_Ha"],
            "pristine_input": pristine["input_name"],
            "pristine_output": pristine["output"]["output_path"],
            "pristine_charge": pristine.get("charge"),
            "pristine_energy_Ha": pristine["output"]["energy_Ha"],
            "delta_E_defect_minus_pristine_Ha": delta_e,
            "delta_E_defect_minus_pristine_eV": delta_e * 27.211386245988,
            "structural_validation": geometry,
            "equivalent_pristine_inputs": [p["input_name"] for p, _ in equivalent],
            "interpretation": (
                "fixed_geometry_total_energy_difference_only; not a full defect "
                "formation energy (chemical potentials/charge corrections absent)"
            ),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    calc_json = []
    for rec in records:
        row = _serializable_record(rec)
        row["structure_summary"] = {
            "lattice_matrix_A": rec["structure"].lattice.matrix.tolist(),
            "n_atoms": len(rec["structure"]),
            "composition": rec["composition"],
            "structure_fingerprint": _structure_fingerprint(rec["structure"]),
        }
        calc_json.append(row)

    summary = {
        "inputs_root": str(inputs_root),
        "outputs_root": str(outputs_root),
        "input_files_found": len(input_files),
        "output_files_found": len(output_files),
        "inputs_parsed": len(records),
        "input_parse_errors": len(parse_errors),
        "outputs_valid": sum(1 for r in records if r["output"]["success"]),
        "output_match_status_counts": dict(Counter(r["output_match_status"] for r in records)),
        "output_status_counts": dict(Counter(r["output"]["status"] for r in records)),
        "scf_converged_count": sum(1 for r in records if r["output"]["scf_converged"]),
        "normal_termination_count": sum(1 for r in records if r["output"]["normal_termination"]),
        "energy_parsed_count": sum(
            1 for r in records
            if r["output"]["energy_Ha"] is not None or r["output"]["status"] == "valid"
        ),
        "unmatched_output_files": [
            str(p.resolve()) for p in output_files
            if str(p.resolve()) not in {
                r["output"].get("output_path") for r in records
                if r["output"].get("output_path")
            }
        ],
        "pristine_inputs": sum(1 for r in records if r.get("defect_type") == "pristine"),
        "validated_energy_pairs": len(pairs),
        "unpaired_defect_inputs": len(unpaired),
        "tolerance_angstrom": tolerance,
        "notes": [
            "Source .inp/.out files are only read, never modified.",
            "Only the last observed SCF status and last total energy are considered.",
            "No CP2K calculation is launched.",
            "Delta E is not a complete thermodynamic defect formation energy.",
            "Spin settings are recorded but no spin-ground-state validation is performed.",
        ],
    }

    (output_dir / "recovered_calculations.json").write_text(
        json.dumps(calc_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "validated_energy_pairs.json").write_text(
        json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "unpaired_or_rejected.json").write_text(
        json.dumps(unpaired, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "input_parse_errors.json").write_text(
        json.dumps(parse_errors, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "recovery_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (output_dir / "calculation_inventory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "input_name", "material", "defect_type", "species_tag", "charge",
            "short_id", "project", "filename_charge_mismatch", "n_atoms", "composition", "output_match_status",
            "output_path", "scf_converged", "normal_termination", "energy_Ha", "output_status",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            out = rec["output"]
            writer.writerow({
                "input_name": rec["input_name"],
                "material": rec.get("material"),
                "defect_type": rec.get("defect_type"),
                "species_tag": rec.get("species_tag"),
                "charge": rec.get("charge"),
                "short_id": rec.get("short_id"),
                "project": rec.get("project"),
                "filename_charge_mismatch": rec.get("filename_charge_mismatch"),
                "n_atoms": rec["n_atoms"],
                "composition": json.dumps(rec["composition"], ensure_ascii=False),
                "output_match_status": rec["output_match_status"],
                "output_path": out.get("output_path"),
                "scf_converged": out.get("scf_converged"),
                "normal_termination": out.get("normal_termination"),
                "energy_Ha": out.get("energy_Ha"),
                "output_status": out.get("status"),
            })

    with (output_dir / "validated_energy_pairs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = [
            "material", "defect_type", "defect_input", "defect_charge",
            "defect_energy_Ha", "pristine_input", "pristine_energy_Ha",
            "delta_E_defect_minus_pristine_Ha", "delta_E_defect_minus_pristine_eV",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: p.get(k) for k in fields} for p in pairs)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Read-only recovery of existing CP2K defect/pristine calculations."
    )
    parser.add_argument("--inputs", required=True, help="Root directory containing existing .inp files")
    parser.add_argument("--outputs", required=True, help="Root directory containing existing CP2K output files")
    parser.add_argument("--output-dir", default="cp2k_recovery", help="New directory for reports; never use an input/output source directory")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="Periodic coordinate matching tolerance in Angstrom")
    args = parser.parse_args()
    if args.tolerance <= 0:
        parser.error("--tolerance must be positive")
    scan(Path(args.inputs), Path(args.outputs), Path(args.output_dir), args.tolerance)


if __name__ == "__main__":
    main()
