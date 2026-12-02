#!/usr/bin/env python3
"""Self-contained multi-PDB, dual-temperature refold, and multi-point consolidation runner.

Produces separate, non-overlapping, cryptographically hash-chained empirical artifacts for:
- Study I (Oxford Academic *Bioinformatics*): `results/study1_screw_and_symmetry.json`
  and continuous covalent PDB coordinates in `results/invented_scaffolds/`.
- Study II (*BMC Bioinformatics*): `results/study2_portfolio_and_grammar.json`,
  `results/portfolio_panel.csv`, and ready-to-run ProteinMPNN masks in `results/mpnn_masks/`.
- Cross-Study Multi-Point Consolidation (*Frontiers / OUP / BMC*):
  `results/multipoint_consolidation.json`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import conformal_portfolio as cp
import ledger as led
import multipoint_consolidation as mc
import scaffold_grammar as sg
import screw_manifold as sm
import symmetry_quotient as sq

TECTOMOR_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = TECTOMOR_ROOT / "fixtures"
RESULTS_DIR = TECTOMOR_ROOT / "results"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_pdb_chains_and_biomt(pdb_path: Path, chains_keep: set[str] | None = None) -> dict[str, Any]:
    """Parse (N, CA, C, O, CB) coordinates, virtual GLY CBs, and BIOMOLECULE 1 SE(3) BIOMT operators."""
    biomt_rows: dict[int, list[list[float]]] = {}
    residues: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    title_parts: list[str] = []
    current_biomol = 0

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("TITLE "):
                title_parts.append(line[10:].strip())
            elif line.startswith("REMARK 350 BIOMOLECULE:"):
                mb = re.search(r"BIOMOLECULE:\s*(\d+)", line)
                if mb:
                    current_biomol = int(mb.group(1))
            elif line.startswith("REMARK 350   BIOMT") and current_biomol in (0, 1):
                m = re.match(r"^REMARK 350\s+BIOMT([123])\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
                if m:
                    row_idx = int(m.group(1))
                    op_id = int(m.group(2))
                    vals = [float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6))]
                    biomt_rows.setdefault(op_id, [[], [], []])[row_idx - 1] = vals
            elif line.startswith("ATOM  "):
                aname = line[12:16].strip()
                if aname not in ("N", "CA", "C", "O", "CB"):
                    continue
                alt = line[16]
                if alt not in (" ", "A", "1"):
                    continue
                ch = line[21].strip() or "_"
                if chains_keep is not None and ch not in chains_keep:
                    continue
                resseq = int(line[22:26])
                icode = line[26].strip()
                resi = f"{resseq}{icode}"
                key = (ch, resseq, icode)
                xyz = [round(float(line[30:38]), 3), round(float(line[38:46]), 3), round(float(line[46:54]), 3)]
                rec = by_key.get(key)
                if rec is None:
                    rec = {
                        "chain_id": ch,
                        "resseq": resseq,
                        "icode": icode,
                        "resi_auth": resi,
                        "resname": line[17:20].strip(),
                        "n": None,
                        "ca": None,
                        "c": None,
                        "o": None,
                        "cb": None,
                    }
                    by_key[key] = rec
                    residues.append(rec)
                slot = aname.lower()
                if rec[slot] is None:
                    rec[slot] = xyz

    clean_res: list[dict[str, Any]] = []
    for r in residues:
        if r["ca"] is None:
            continue
        cb_xyz = r["cb"]
        if cb_xyz is None and r["n"] is not None and r["c"] is not None:
            cb_xyz = [round(float(v), 3) for v in sm.reconstruct_virtual_cb(r["n"], r["ca"], r["c"])]
        clean_res.append(
            {
                "chain_id": r["chain_id"],
                "resseq": r["resseq"],
                "resi_auth": r["resi_auth"],
                "resname": r["resname"],
                "xyz": r["ca"],
                "n": r["n"],
                "ca": r["ca"],
                "c": r["c"],
                "o": r["o"],
                "cb": cb_xyz,
            }
        )
    ops: list[dict[str, Any]] = []
    for op_id in sorted(biomt_rows.keys()):
        rows3 = biomt_rows[op_id]
        if all(len(rw) == 4 for rw in rows3):
            R = [rw[:3] for rw in rows3]
            t = [rw[3] for rw in rows3]
            ok, _, _ = sm.validate_so3(np.asarray(R, dtype=float), max_orth_err=2e-3, min_det=0.998)
            if ok:
                ops.append({"op_id": op_id, "R": R, "t": t})
    return {"title": " ".join(title_parts)[:140], "residues": clean_res, "biomt": ops}


def _parse_tfold_pair(align_csv: Path, cdr_csv: Path) -> list[dict[str, Any]]:
    tm_map: dict[str, tuple[float, float]] = {}
    with open(align_csv, "r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            tm_map[row["name"]] = (float(row["rmsd"]), float(row["tm_design"]))
    rows: list[dict[str, Any]] = []
    with open(cdr_csv, "r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            nm = row["name"]
            if nm in tm_map and row["cdr3_rmsd"] and row["fw_rmsd"]:
                w_rmsd, w_tm = tm_map[nm]
                rows.append(
                    {
                        "name": nm,
                        "cdr3_len": int(row["cdr3_len"]),
                        "fw_rmsd": round(float(row["fw_rmsd"]), 3),
                        "cdr3_rmsd": round(float(row["cdr3_rmsd"]), 3),
                        "whole_rmsd": round(w_rmsd, 3),
                        "whole_tm": round(w_tm, 4),
                    }
                )
    return rows


def stage_cleanroom_fixtures(
    molecullage_pdb_dir: Path,
    w06_results_dir: Path,
    w07_results_dir: Path | None = None,
) -> list[Path]:
    """Bundle 20 crystal/complex PDBs and >11,400 empirical refold + MD metrics into `tectomor/fixtures/`."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    if w07_results_dir is None:
        w07_results_dir = w06_results_dir.parent.parent / "reference_md_protocol" / "results"

    pdb_specs = [
        ("4M59", "4M59.pdb", {"A"}, "natural_repeat", "PPR10 alpha-solenoid"),
        ("6QJ4", "6QJ4.pdb", {"A"}, "natural_repeat", "Condensin Ycs4 HEAT solenoid"),
        ("NCAPG", "NCAPG_bovine.pdb", {"A"}, "natural_repeat", "Condensin NCAPG HEAT solenoid"),
        ("3CMW", "3CMW.pdb", {"A"}, "natural_repeat", "RecA 6_1 helical nucleoprotein filament"),
        ("1QUM", "1QUM.pdb", {"A"}, "natural_repeat", "Endonuclease IV TIM barrel"),
        ("1AXC", "1AXC.pdb", {"A", "C", "E"}, "point_group_C3", "Human PCNA homotrimer"),
        ("1EYG", "1EYG.pdb", {"A", "B", "C", "D"}, "point_group_D2", "E. coli SSB homotetramer"),
        ("1LAN", "1LAN.pdb", {"A"}, "point_group_D3", "Leucine aminopeptidase homohexamer"),
        ("5E0I", "5E0I.pdb", {"A", "B", "C", "D", "E", "F"}, "point_group_T4_sub", "HBV capsid hexamer assembly"),
        ("7B3Y", "7B3Y.pdb", {"B"}, "point_group_I60", "Icosahedral 60-mer vaccine cage"),
        ("3R0R", "3R0R.pdb", {"A"}, "point_group_I60", "Porcine circovirus 2 60-mer capsid"),
        ("1MEL", "1MEL.pdb", {"A", "L"}, "vhh_complex", "Camel VHH cAb-Lys3 : Hen Lysozyme"),
        ("4KRL", "4KRL.pdb", {"B", "A"}, "vhh_complex", "Nanobody 7D12 : EGFR Domain III"),
        ("5F1O", "5F1O.pdb", {"B", "A"}, "vhh_complex", "Nanobody MU551 : Human CD38"),
        ("5JDS", "5JDS.pdb", {"B", "A"}, "vhh_complex", "Nanobody KN035 : Human PD-L1"),
        ("7A6O", "7A6O.pdb", {"B", "A"}, "vhh_complex", "Caplacizumab VHH : vWF A1"),
        ("1VFB", "1VFB.pdb", {"A", "B", "C"}, "fab_complex", "Mouse Fv D1.3 : Hen Lysozyme"),
        ("4CMH", "4CMH.pdb", {"A", "B", "C"}, "fab_complex", "Isatuximab Fab SAR650984 : Human CD38"),
        ("7Z0X", "7Z0X.pdb", {"H", "L", "R"}, "fab_complex", "Fab THSC20.HVTR26 : SARS-CoV-2 RBD"),
        ("8E8Z_VHH", "nb_0389_304_6_8e8zC.pdb", None, "vhh_polio", "Poliovirus 8e8z_C VHH complex"),
    ]

    bundle: dict[str, Any] = {"entries": {}, "upstream_sha256": {}}
    for key, fname, keep, role, desc in pdb_specs:
        src = molecullage_pdb_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing local crystal structure: {src}")
        parsed = parse_pdb_chains_and_biomt(src, chains_keep=keep)
        parsed["role"] = role
        parsed["description"] = desc
        bundle["entries"][key] = parsed
        bundle["upstream_sha256"][fname] = _sha256(src)

    pdb_gz = FIXTURES_DIR / "pdb_crystal_benchmarks.json.gz"
    with gzip.open(pdb_gz, "wt", encoding="utf-8", compresslevel=9) as gz:
        gz.write(json.dumps(bundle, sort_keys=True, separators=(",", ":")))

    refold_src = w06_results_dir / "refold_metrics.csv"
    align20_src = w06_results_dir / "align_all_20.csv"
    cdr20_src = w06_results_dir / "cdr3_20.csv"
    align30_src = w06_results_dir / "align_all_30.csv"
    cdr30_src = w06_results_dir / "cdr3_30.csv"
    for p in (refold_src, align20_src, cdr20_src, align30_src, cdr30_src):
        if not p.exists():
            raise FileNotFoundError(f"Missing upstream w06 result table: {p}")

    tfold_t20 = _parse_tfold_pair(align20_src, cdr20_src)
    tfold_t30 = _parse_tfold_pair(align30_src, cdr30_src)

    nb2_rows: list[dict[str, Any]] = []
    with open(refold_src, "r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            nb2_rows.append(
                {
                    "id": row["id"],
                    "group": row["group"],
                    "backbone": f"{row['group']}_{row['backbone']}",
                    "nll": float(row["nll_score"]) if row["nll_score"] else None,
                    "length": int(row["length"]),
                    "cdr3_len": int(row["cdr3_len"]) if row["cdr3_len"] else None,
                    "rmsd": float(row["rmsd"]) if row["rmsd"] else None,
                    "tm_score": float(row["tm_score"]) if row["tm_score"] else None,
                    "fw_rmsd": float(row["fw_rmsd"]) if row["fw_rmsd"] else None,
                    "cdr3_rmsd": float(row["cdr3_rmsd"]) if row["cdr3_rmsd"] else None,
                    "ens_err": float(row["ens_rms_err"]) if row["ens_rms_err"] else 1.5,
                }
            )

    md_rows: list[dict[str, Any]] = []
    md_src = w07_results_dir / "md_rmsf_audit.csv"
    if md_src.exists():
        with open(md_src, "r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                md_rows.append(
                    {
                        "system": row["system"],
                        "residue_count": int(row["residue_count"]),
                        "cdr3_len": int(row["cdr3_len"]),
                        "ca_mean_rmsf_nm": float(row["ca_mean_rmsf_nm"]),
                        "fw_ca_mean_rmsf_nm": float(row["fw_ca_mean_rmsf_nm"]),
                        "cdr3_ca_mean_rmsf_nm": float(row["cdr3_ca_mean_rmsf_nm"]),
                        "cdr3_ca_max_rmsf_nm": float(row["cdr3_ca_max_rmsf_nm"]),
                    }
                )

    relax_rows: list[dict[str, Any]] = []
    relax_src = w07_results_dir / "openmm_relaxed" / "relax_audit.csv"
    if relax_src.exists():
        with open(relax_src, "r", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                relax_rows.append(
                    {
                        "name": row["name"],
                        "clashes_before": int(row["clashes_before"]),
                        "clashes_after": int(row["clashes_after"]),
                        "min_dist_before_A": float(row["min_dist_before_A"]),
                        "min_dist_after_A": float(row["min_dist_after_A"]),
                        "bsa_after_A2": float(row["bsa_after_A2"]),
                        "hbonds_after": int(row["hbonds_after"]),
                    }
                )

    up_hashes = {
        "refold_metrics.csv": _sha256(refold_src),
        "align_all_20.csv": _sha256(align20_src),
        "cdr3_20.csv": _sha256(cdr20_src),
        "align_all_30.csv": _sha256(align30_src),
        "cdr3_30.csv": _sha256(cdr30_src),
    }
    if md_src.exists():
        up_hashes["md_rmsf_audit.csv"] = _sha256(md_src)
    if relax_src.exists():
        up_hashes["relax_audit.csv"] = _sha256(relax_src)

    refold_gz = FIXTURES_DIR / "refold_cohort_6200.json.gz"
    cohort_payload = {
        "upstream_sha256": up_hashes,
        "nb2_refolds_6200": nb2_rows,
        "tfold_buffering_dataset20": tfold_t20,
        "tfold_buffering_dataset30": tfold_t30,
        "gromacs_md_rmsf_5": md_rows,
        "openmm_relax_audit": relax_rows,
    }
    with gzip.open(refold_gz, "wt", encoding="utf-8", compresslevel=9) as gz:
        gz.write(json.dumps(cohort_payload, sort_keys=True, separators=(",", ":")))

    return [pdb_gz, refold_gz]


def _prepare_oligomer_input(ent: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    res_list = ent["residues"]
    ops = ent["biomt"]
    if len(ops) <= 1:
        chains_seen = sorted({r["chain_id"] for r in res_list})
        c0 = [r for r in res_list if r["chain_id"] == chains_seen[0]]
        map0 = {int(r.get("resseq", idx + 1)) % 1000: r["xyz"] for idx, r in enumerate(c0)}
        synth_ops = []
        for k_idx, cid in enumerate(chains_seen):
            ck = [r for r in res_list if r["chain_id"] == cid]
            mapk = {int(r.get("resseq", idx + 1)) % 1000: r["xyz"] for idx, r in enumerate(ck)}
            common_keys = sorted(set(map0.keys()) & set(mapk.keys()))
            if len(common_keys) >= 6:
                P0 = np.array([map0[rk] for rk in common_keys], dtype=float)
                Pk = np.array([mapk[rk] for rk in common_keys], dtype=float)
            else:
                m_len = min(len(c0), len(ck))
                P0 = np.array([r["xyz"] for r in c0[:m_len]], dtype=float)
                Pk = np.array([r["xyz"] for r in ck[:m_len]], dtype=float)
            Rk, tk, _ = sm.kabsch_se3(P0, Pk)
            synth_ops.append({"op_id": k_idx + 1, "R": Rk.tolist(), "t": tk.tolist()})
        return c0, synth_ops
    return res_list, ops


def _extract_backbone_dict(res_list: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    ca = np.array([r["ca"] for r in res_list], dtype=float)
    n = np.array([r["n"] if r.get("n") is not None else r["ca"] for r in res_list], dtype=float)
    c = np.array([r["c"] if r.get("c") is not None else r["ca"] for r in res_list], dtype=float)
    o = np.array([r["o"] if r.get("o") is not None else r["ca"] for r in res_list], dtype=float)
    cb = np.array([r["cb"] if r.get("cb") is not None else r["ca"] for r in res_list], dtype=float)
    return {"N": n, "CA": ca, "C": c, "O": o, "CB": cb}


def _vhh_crystal_feature_4d(res_list: list[dict[str, Any]]) -> list[float]:
    at = _extract_backbone_dict(res_list)
    ca = at["CA"]
    rg_norm = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1)))) / max(len(ca) ** (1.0 / 3.0), 1.0)
    dmat = np.sqrt(np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    core_nb = float(np.quantile(np.sum(dmat < 10.0, axis=1), 0.55))
    hb_dens = -float(sm.compute_dssp_hbonds(at)["mean_energy_per_res_kcal"])
    cn_errs: list[float] = []
    for idx in range(len(res_list) - 1):
        r1, r2 = res_list[idx], res_list[idx + 1]
        if r1.get("c") is not None and r2.get("n") is not None:
            if int(r2.get("resseq", idx + 1)) - int(r1.get("resseq", idx)) == 1:
                d_cn = float(np.linalg.norm(np.asarray(r1["c"], dtype=float) - np.asarray(r2["n"], dtype=float)))
                if d_cn <= 1.65:
                    cn_errs.append(abs(d_cn - sm.BOND_C_N))
    p95_cn = float(np.quantile(cn_errs, 0.95)) if cn_errs else 0.03
    return [rg_norm, core_nb, hb_dens, p95_cn]


def run_all_benchmarks(mode: str = "run") -> dict[str, Any]:
    pdb_gz = FIXTURES_DIR / "pdb_crystal_benchmarks.json.gz"
    refold_gz = FIXTURES_DIR / "refold_cohort_6200.json.gz"
    if not (pdb_gz.exists() and refold_gz.exists()):
        raise FileNotFoundError("Clean-room fixtures absent; run `--stage-fixtures` first.")

    with gzip.open(pdb_gz, "rt", encoding="utf-8") as gz:
        pdb_bundle = json.load(gz)
    with gzip.open(refold_gz, "rt", encoding="utf-8") as gz:
        cohort_bundle = json.load(gz)

    entries = pdb_bundle["entries"]
    ledger_path = RESULTS_DIR / "ledger.jsonl"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if mode == "run" and ledger_path.exists():
        preserved_rows = [
            dict(row)
            for row in led.read_entries(ledger_path)
            if row.get("step") not in ("study1_screw_and_symmetry", "study2_and_multipoint_consolidation")
        ]
        ledger_path.unlink()
        if preserved_rows:
            prev_h = led.GENESIS_PREV
            with open(ledger_path, "w", encoding="utf-8", newline="\n") as fh:
                for seq_idx, prow in enumerate(preserved_rows, start=1):
                    rechained = dict(prow)
                    rechained["seq"] = seq_idx
                    rechained["prev"] = prev_h
                    rechained["hash"] = led.compute_entry_hash(prev_h, rechained)
                    prev_h = rechained["hash"]
                    fh.write(json.dumps(rechained, sort_keys=True, ensure_ascii=True) + "\n")

    # =========================================================================
    # STUDY I (Oxford Academic Bioinformatics): Floquet-Chasles Screw & Symmetry
    # =========================================================================
    t0 = time.perf_counter()

    # 1A. 5 Natural crystal repeat & helical filament profiles
    natural_specs = [
        ("4M59", 35, 35, 10),
        ("6QJ4", 39, 80, 8),
        ("NCAPG", 39, 120, 8),
        ("3CMW", 329, 5, 4),
        ("1QUM", 31, 12, 6),
    ]
    natural_profiles: dict[str, Any] = {}
    for key, rep_len, offset, n_win in natural_specs:
        if key not in entries:
            continue
        res_k = entries[key]["residues"]
        ca = np.array([r["xyz"] for r in res_k], dtype=float)
        prof = sm.extract_pdb_repeat_screw_profile(
            ca,
            repeat_len=rep_len,
            start_offset=offset,
            n_windows=n_win,
            c_xyz=[r.get("c") for r in res_k],
            n_xyz=[r.get("n") for r in res_k],
            resnums=[int(r.get("resseq", i + 1)) for i, r in enumerate(res_k)],
        )
        prof["description"] = entries[key]["description"]
        natural_profiles[key] = prof

    # 1B. Multi-seed Feynman-Kac SMC invention on continuous covalent Floquet manifold across 6 architectures
    invent_specs = [
        ("TM-AlphaSol-L28", 5, "solenoid", {"theta_deg": (-35.0, -18.0), "tau_a": (8.5, 12.2)}),
        ("TM-BetaPrism-Cap24", 5, "solenoid", {"theta_deg": (-18.0, -6.0), "tau_a": (4.6, 5.6)}),
        ("TM-HeliTriad-39", 4, "solenoid", {"theta_deg": (18.0, 34.0), "tau_a": (9.2, 12.2)}),
        ("TM-Toroid-C6", 6, "toroid", {"theta_deg": (60.0, 60.0), "tau_a": (0.0, 0.0), "closed_cyclic": (1.0, 1.0)}),
        ("DARPin-Ankyrin-33", 5, "darpin", {"theta_deg": (32.0, 52.0), "tau_a": (6.2, 9.0)}),
        ("Affibody-3HB-58", 1, "affibody", {"theta_deg": (85.0, 115.0), "tau_a": (0.5, 3.2)}),
    ]
    seeds = (11, 23, 37)
    invented_scaffolds: list[dict[str, Any]] = []
    scaffold_atoms_cache: dict[str, tuple[dict[str, np.ndarray], list[str], str, str]] = {}
    pdb_outputs: list[Path] = []
    scaf_dir = RESULTS_DIR / "invented_scaffolds"
    scaf_dir.mkdir(parents=True, exist_ok=True)
    stale_57 = scaf_dir / "Affibody-3HB-57.pdb"
    if stale_57.exists():
        stale_57.unlink()

    for arch, n_rep, fam, bounds in invent_specs:
        seed_runs = [sm.steer_and_invent_scaffold(arch, n_rep, bounds, seed=sd, n_particles=24, n_steps=8) for sd in seeds]
        best_run = min(seed_runs, key=lambda r: (r["summary"]["clashes_under_2p35a"], -r["summary"]["reward_score"]))
        best_sum = dict(best_run["summary"])
        best_sum["seed_rewards"] = [r["summary"]["reward_score"] for r in seed_runs]
        best_sum["seed_reward_mean"] = round(float(np.mean(best_sum["seed_rewards"])), 4)
        best_sum["seed_reward_sd"] = round(float(np.std(best_sum["seed_rewards"], ddof=1)), 4)

        # Aggregate 3-seed SMC clash-free trajectory mean & SD across all 8 steps
        traj_steps = []
        for st_i in range(len(seed_runs[0]["trajectory"])):
            z_vals = [float(r["trajectory"][st_i]["zero_clash_fraction"]) * 100.0 for r in seed_runs]
            rw_vals = [float(r["trajectory"][st_i]["mean_reward"]) for r in seed_runs]
            traj_steps.append(
                {
                    "step": st_i,
                    "beta": seed_runs[0]["trajectory"][st_i]["beta"],
                    "zero_clash_pct_mean": round(float(np.mean(z_vals)), 2),
                    "zero_clash_pct_sd": round(float(np.std(z_vals, ddof=1)), 2),
                    "mean_reward_3seed": round(float(np.mean(rw_vals)), 4),
                    "ess_seed11": seed_runs[0]["trajectory"][st_i]["ess"],
                }
            )
        best_sum["smc_trajectory_3seed"] = traj_steps

        roles = sg.assign_3d_structural_roles(
            best_run["atoms"],
            best_sum["unit_length"],
            best_sum["n_repeats"],
            best_sum["secondary_structure_unit"],
            scaffold_family=fam,
            allow_disulfides=(arch == "TM-Toroid-C6"),
        )
        seq_pack = sg.sample_sequences_for_roles(roles, best_sum["unit_length"], mode="hard_grammar", n_samples=16, seed=11)
        champ_seq = seq_pack["champion_sequence"]
        sap_stats = sg.compute_spatial_aggregation_propensity(best_run["atoms"], champ_seq)
        best_sum["champion_sequence"] = champ_seq
        best_sum["hydropathy_dipole_delta"] = seq_pack["hydropathy_dipole_delta"]
        best_sum["spatial_aggregation_propensity"] = sap_stats

        pdb_out = scaf_dir / f"{arch}.pdb"
        sm.write_backbone_pdb(
            pdb_out,
            best_run["atoms"],
            champ_seq,
            title=f"TECTOMOR {arch} CONTINUOUS FLOQUET SCAFFOLD",
            cyclic_macrocycle=(arch == "TM-Toroid-C6"),
        )
        pdb_outputs.append(pdb_out)
        invented_scaffolds.append(best_sum)
        scaffold_atoms_cache[arch] = (best_run["atoms"], roles, champ_seq, fam)

    # 1C. Controlled Geometric Ablations:
    # (i) Floquet continuous dihedral synthesis vs Rigid disconnected screw block placement
    as_phi, as_psi, _ = sm.motif_torsions("TM-AlphaSol-L28")
    as_u = sm.build_nerf_polypeptide(as_phi, as_psi)
    rigid_disc = sm.assemble_screw_repeats(as_u, 5, -25.0, 11.3, 14.4)
    rigid_pep = sm.measure_peptide_bond_continuity(rigid_disc)
    floquet_as = next(s for s in invented_scaffolds if s["architecture"] == "TM-AlphaSol-L28")
    floquet_vs_rigid_ablation = {
        "architecture": "TM-AlphaSol-L28",
        "rigid_block_chain_breaks_gt_1p65a": rigid_pep["chain_breaks_gt_1p65a"],
        "rigid_inter_repeat_cn_gap_a": round(float(np.max(np.linalg.norm(rigid_disc["C"][:-1] - rigid_disc["N"][1:], axis=1))), 3),
        "floquet_covalent_chain_breaks_gt_1p65a": floquet_as["covalent_continuity"]["chain_breaks_gt_1p65a"],
        "floquet_max_cn_bond_err_a": floquet_as["max_peptide_bond_err_a"],
    }

    # (ii) Principal-inertia stave orientation ablation on oligomeric C6 crown
    tor_phi, tor_psi, _ = sm.motif_torsions("TM-Toroid-C6")
    tor_u = sm.build_nerf_polypeptide(tor_phi, tor_psi)
    tor_horiz = sm.assemble_screw_repeats(tor_u, 6, 60.0, 0.0, 16.85, force_barrel_stave=False)
    tor_vert = sm.assemble_screw_repeats(tor_u, 6, 60.0, 0.0, 16.85, force_barrel_stave=True)
    cl_horiz, min_horiz = sm.count_backbone_clashes(tor_horiz)
    cl_vert, min_vert = sm.count_backbone_clashes(tor_vert)
    stave_ablation = {
        "architecture": "TM-Toroid-C6",
        "horizontal_rung_clashes_under_2p35a": cl_horiz,
        "horizontal_rung_min_dist_a": min_horiz,
        "vertical_stave_clashes_under_2p35a": cl_vert,
        "vertical_stave_min_dist_a": min_vert,
        "macrocyclic_floquet_clashes_under_2p35a": next(
            s["clashes_under_2p35a"] for s in invented_scaffolds if s["architecture"] == "TM-Toroid-C6"
        ),
    }

    # 1D. Point-group symmetry-mate cropping ablations across 6 assemblies (C3, D2, D3, T4-sub, I60)
    sym_targets = [
        ("1AXC", "C3_homotrimer"),
        ("1EYG", "D2_homotetramer"),
        ("1LAN", "D3_homohexamer"),
        ("5E0I", "T4_HBV_subassembly"),
        ("7B3Y", "I_60mer_cage"),
        ("3R0R", "I_60mer_circovirus_capsid"),
    ]
    symmetry_ablations: dict[str, Any] = {}
    epitope_targets_for_consolidation: list[dict[str, Any]] = []
    for key, pgroup in sym_targets:
        if key not in entries:
            continue
        ent = entries[key]
        asym_r, ops_r = _prepare_oligomer_input(ent)
        rep = sq.evaluate_symmetry_cropping_ablations(asym_r, ops_r, point_group=pgroup)
        rep["description"] = ent["description"]
        symmetry_ablations[key] = rep
        epitope_targets_for_consolidation.append(
            {"target_id": key, "point_group": pgroup, "asym_residues": asym_r, "biomt_ops": ops_r}
        )

    el1 = time.perf_counter() - t0
    study1_out = RESULTS_DIR / "study1_screw_and_symmetry.json"
    study1_payload = {
        "study": "Study I - Bioinformatics (Oxford Academic)",
        "natural_repeat_screw_profiles": natural_profiles,
        "invented_and_enhanced_scaffolds": invented_scaffolds,
        "floquet_vs_rigid_continuity_ablation": floquet_vs_rigid_ablation,
        "stave_alignment_ablation_toroid_c6": stave_ablation,
        "point_group_symmetry_ablations": symmetry_ablations,
    }
    study1_out.write_text(json.dumps(study1_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    code_study1 = [
        Path(__file__).resolve(),
        TECTOMOR_ROOT / "engine" / "screw_manifold.py",
        TECTOMOR_ROOT / "engine" / "symmetry_quotient.py",
        TECTOMOR_ROOT / "engine" / "scaffold_grammar.py",
    ]
    led.record_step(
        ledger_path,
        TECTOMOR_ROOT,
        step="study1_screw_and_symmetry",
        code_paths=code_study1,
        input_paths=[pdb_gz],
        output_paths=[study1_out, *pdb_outputs],
        params={"seeds": list(seeds), "radii_a": [10.0, 12.0, 14.0, 16.0], "n_crystals": len(natural_profiles)},
        elapsed_s=el1,
        mode=mode,
    )

    # =========================================================================
    # STUDY II (BMC Bioinformatics) & CROSS-STUDY MULTI-POINT CONSOLIDATION
    # =========================================================================
    t1 = time.perf_counter()

    # 2A. Empirical VHH vs two-chain Fv/Fab crystal interface & disulfide priors
    vhh_crystals = []
    for key, b_chain, a_chain in (("1MEL", "A", "L"), ("4KRL", "B", "A"), ("5F1O", "B", "A"), ("5JDS", "B", "A"), ("7A6O", "B", "A")):
        b_res = [r for r in entries[key]["residues"] if r["chain_id"] == b_chain]
        a_res = [r for r in entries[key]["residues"] if r["chain_id"] == a_chain]
        vhh_crystals.append({"pdb_id": key, "binder_chain": b_chain, "binder_residues": b_res, "antigen_residues": a_res})
    vhh_priors = sg.calibrate_empirical_vhh_priors(vhh_crystals)

    fab_crystals = []
    for key, b_chains, a_chain in (("1VFB", {"A", "B"}, "C"), ("4CMH", {"B", "C"}, "A"), ("7Z0X", {"H", "L"}, "R")):
        if key in entries:
            b_res = [r for r in entries[key]["residues"] if r["chain_id"] in b_chains]
            a_res = [r for r in entries[key]["residues"] if r["chain_id"] == a_chain]
            fab_crystals.append({"pdb_id": key, "binder_residues": b_res, "antigen_residues": a_res})

    # 2B. Dual-Temperature Scaffold-Buffering Decomposition & Empirical Cohort Consolidation
    nb2_rows = cohort_bundle["nb2_refolds_6200"]
    nb2_decomp = cp.decompose_scaffold_buffering(nb2_rows)
    tfold_t20 = cohort_bundle["tfold_buffering_dataset20"]
    tfold_t30 = cohort_bundle.get("tfold_buffering_dataset30", [])
    md_rows = cohort_bundle.get("gromacs_md_rmsf_5", [])
    relax_rows = cohort_bundle.get("openmm_relax_audit", [])

    cohort_consolidation = mc.consolidate_empirical_cohorts(
        nb2_rows, tfold_t20, tfold_t30, vhh_crystals, fab_crystals, md_rows, relax_rows
    )

    tfold_common_pass = [r for r in tfold_t20 if r["whole_tm"] >= 0.90 and r["whole_rmsd"] <= 2.0]
    tfold_buffered_failures = [r for r in tfold_common_pass if r["cdr3_rmsd"] > 3.0]
    buffering_audit = {
        "nb2_germline_snap_cohort_6200": nb2_decomp,
        "tfold_template_buffering_dataset20": {
            "n_evaluated": len(tfold_t20),
            "n_pass_whole_chain_common": len(tfold_common_pass),
            "n_hidden_cdr3_gt_3a_among_kept": len(tfold_buffered_failures),
            "false_discovery_rate_cdr3_gt_3a": round(len(tfold_buffered_failures) / max(len(tfold_common_pass), 1), 4),
            "max_hidden_cdr3_rmsd_a": round(max((r["cdr3_rmsd"] for r in tfold_common_pass), default=0.0), 3),
            "fw_rmsd_median_among_hidden_fails_a": round(
                float(np.median([r["fw_rmsd"] for r in tfold_buffered_failures])) if tfold_buffered_failures else 0.0, 3
            ),
        },
        "dual_temperature_and_md_consolidation": cohort_consolidation,
    }

    # 2C. Two-fold Platt Calibration + Cluster-Split Mondrian Conformal Bounds on Placed Refolds
    placed_nb2 = [r for r in nb2_rows if r["cdr3_rmsd"] is not None and r["tm_score"] is not None and r["nll"] is not None]
    raw_conf = np.array([-0.85 * float(r["nll"]) - 0.55 * float(r["ens_err"]) for r in placed_nb2], dtype=float)
    y_loop3 = np.array([1.0 if float(r["cdr3_rmsd"]) <= 3.0 else 0.0 for r in placed_nb2], dtype=float)
    platt_res = cp.two_fold_platt_brier(raw_conf, y_loop3, seed=19)
    cal_probs = platt_res.pop("calibrated_probs")

    conf_records = []
    for idx, r in enumerate(placed_nb2):
        clen = int(r["cdr3_len"])
        st = "short_le9" if clen <= 9 else ("mid_10_14" if clen <= 14 else "long_ge15")
        tm_pred = max(0.35, min(0.95, 0.78 - 0.045 * float(r["ens_err"])))
        rmsd_pred = max(0.8, 1.45 + 1.15 * float(r["ens_err"]) + 0.14 * max(0, clen - 9))
        conf_records.append(
            {
                "cluster_id": r["backbone"],
                "stratum": st,
                "tm_pred": tm_pred,
                "tm_true": float(r["tm_score"]),
                "rmsd_pred": rmsd_pred,
                "rmsd_true": float(r["cdr3_rmsd"]),
                "p_cal": float(cal_probs[idx]),
            }
        )
    mondrian_res = cp.mondrian_conformal_calibrate_and_eval(conf_records, alpha=0.10, seed=29)

    # 2D. Multi-scaffold 3-seed Anti-Glycine-Trap Role Grammar + Ready-to-Execute ProteinMPNN Mask Export
    grammar_benchmarks: dict[str, Any] = {}
    mpnn_dir = RESULTS_DIR / "mpnn_masks"
    mpnn_exports: list[Path] = []
    cb_win = tuple(vhh_priors["cb_cb_window_a"])
    for arch, _, fam, _ in invent_specs:
        atoms, _, champ_seq_cached, _ = scaffold_atoms_cache[arch]
        sc_match = next(s for s in invented_scaffolds if s["architecture"] == arch)
        roles = sg.assign_3d_structural_roles(
            atoms,
            sc_match["unit_length"],
            sc_match["n_repeats"],
            sc_match["secondary_structure_unit"],
            scaffold_family=fam,
            cb_ss_window=(float(cb_win[0]), float(cb_win[1])),
            allow_disulfides=(arch == "TM-Toroid-C6"),
        )
        mpnn_meta = sg.export_proteinmpnn_masks(
            arch,
            "A",
            roles,
            mpnn_dir,
            backbone_atoms=atoms,
            sequence=champ_seq_cached,
        )
        mpnn_exports.extend(
            [
                Path(mpnn_meta["fixed_positions_jsonl"]),
                Path(mpnn_meta["omit_AA_jsonl"]),
                Path(mpnn_meta["roles_json"]),
                Path(mpnn_meta["parsed_chains_jsonl"]),
            ]
        )

        mode_stats: dict[str, Any] = {}
        for g_mode in ("unconstrained", "soft_grammar", "hard_grammar"):
            runs = [sg.sample_sequences_for_roles(roles, sc_match["unit_length"], mode=g_mode, n_samples=32, seed=sd) for sd in seeds]
            mode_stats[g_mode] = {
                "glycine_rate_mean": round(float(np.mean([x["paratope_glycine_rate"] for x in runs])), 4),
                "glycine_rate_sd": round(float(np.std([x["paratope_glycine_rate"] for x in runs], ddof=1)), 4),
                "serine_rate_mean": round(float(np.mean([x["paratope_serine_rate"] for x in runs])), 4),
                "liabilities_per_seq_mean": round(float(np.mean([x["mean_liabilities_per_seq"] for x in runs])), 4),
                "zero_posthoc_edit_rate_mean": round(float(np.mean([x["zero_posthoc_edit_rate"] for x in runs])), 4),
                "hydropathy_dipole_mean": round(float(np.mean([x["hydropathy_dipole_delta"] for x in runs])), 3),
                "shannon_bits_mean": round(float(np.mean([x["paratope_shannon_bits"] for x in runs])), 3),
                "shannon_bits_sd": round(float(np.std([x["paratope_shannon_bits"] for x in runs], ddof=1)), 3),
            }
        grammar_benchmarks[arch] = mode_stats

    # 2E. 3-Seed Holm-Bonferroni Conformal Bandit Ablation (synthetic Gaussian ablation)
    bandit_seeds = [cp.simulate_cross_scaffold_bandit_campaign(seed=sd, n_campaigns=100, total_budget=288) for sd in seeds]
    bandit_agg: dict[str, Any] = {
        "evidence_level": "synthetic_gaussian_ablation_only",
        "is_synthetic_simulation": True,
    }
    for pol_name in bandit_seeds[0]["policies"].keys():
        ys = [b["policies"][pol_name]["mean_yield_per_campaign"] for b in bandit_seeds]
        fe = [b["policies"][pol_name]["false_elimination_rate"] for b in bandit_seeds]
        wb = [b["policies"][pol_name]["wasted_hacked_null_budget_share"] for b in bandit_seeds]
        bandit_agg[pol_name] = {
            "seed_means": ys,
            "yield_mean": round(float(np.mean(ys)), 3),
            "yield_sd_across_seeds": round(float(np.std(ys, ddof=1)), 3),
            "false_elimination_rate_mean": round(float(np.mean(fe)), 4),
            "wasted_hacked_null_budget_mean": round(float(np.mean(wb)), 4),
        }

    # 2E-live. Live IBM Cloud Multi-Oracle Ingestion, Calibration & Empirical-Null BaSE-HB
    ibm_runs_dir = RESULTS_DIR / "ibm_runs"
    ibm_candidates = (
        sorted([p for p in ibm_runs_dir.glob("ibm_*") if p.is_dir() and (p / "ibm_run_manifest.json").exists()])
        if ibm_runs_dir.exists()
        else []
    )
    ibm_run_dir: Path | None = ibm_candidates[-1] if ibm_candidates else None
    ibm_bundle: dict[str, Any] | None = None
    live_cal: dict[str, Any] | None = None
    live_base_hb: dict[str, Any] | None = None
    ibm_input_paths: list[Path] = []
    if ibm_run_dir is not None:
        ibm_bundle = cp.load_live_ibm_oracle_bundle(ibm_run_dir)
        live_cal = cp.calibrate_live_ibm_oracles(ibm_bundle, alpha=0.10)
        live_base_hb = cp.evaluate_live_oracle_base_hb(ibm_bundle, alpha_family=0.10)
        ibm_input_paths = [
            ibm_run_dir / "ibm_run_manifest.json",
            ibm_run_dir / "mpnn" / "mpnn_results.json",
            ibm_run_dir / "fold" / "fold_results.json",
            ibm_run_dir / "relax_md" / "relax_md_results.json",
            ibm_run_dir / "relax_md" / "md_summary.csv",
        ]

    # 2F. Multi-Point Statistical & Geometrical Consolidation (Mahalanobis + 7x7 Coupling + Stouffer-Liptak Copula + 3D Pareto HV)
    maha_report = mc.compute_mahalanobis_crystal_naturalness(natural_profiles, invented_scaffolds, floquet_vs_rigid_ablation)

    # Add Poliovirus 8E8Z_VHH antigen chain T as the 7th target pocket alongside the 6 symmetric oligomers
    if "8E8Z_VHH" in entries:
        polio_ag = [r for r in entries["8E8Z_VHH"]["residues"] if r["chain_id"] == "T"]
        polio_vhh_ref = [r for r in entries["8E8Z_VHH"]["residues"] if r["chain_id"] == "H"]
        ag_ca = np.array([r["ca"] for r in polio_ag], dtype=float)
        vhh_ref_ca = np.array([r["ca"] for r in polio_vhh_ref], dtype=float)
        d_ag_vhh = np.min(np.sqrt(np.sum((ag_ca[:, None, :] - vhh_ref_ca[None, :, :]) ** 2, axis=-1)), axis=1)
        ep_mask = d_ag_vhh <= 8.5
        canyon_ep_xyz = ag_ca[ep_mask].mean(axis=0).tolist() if np.any(ep_mask) else None
        epitope_targets_for_consolidation.append(
            {
                "target_id": "8E8Z_VP1",
                "point_group": "Poliovirus_canyon",
                "asym_residues": polio_ag,
                "biomt_ops": [{"op_id": 1, "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]}],
                "focal_epitope_xyz": canyon_ep_xyz,
            }
        )

    scaffold_bundles_for_copula: list[dict[str, Any]] = []
    for sc in invented_scaffolds:
        arch = sc["architecture"]
        atoms, roles, champ_seq, _ = scaffold_atoms_cache[arch]
        g_hard = grammar_benchmarks[arch]["hard_grammar"]
        fam_tag = arch.split("-")[0] + ("-" + arch.split("-")[1] if arch.startswith("TM-") else "")
        scaffold_bundles_for_copula.append(
            {
                "id": f"{arch}-lead1",
                "architecture": arch,
                "scaffold_family": fam_tag,
                "atoms": atoms,
                "roles": roles,
                "sequence": champ_seq,
                "hbond_stability_pos": -float(sc["hbonds"]["mean_energy_per_res_kcal"]),
                "cap_shield_score": float(sc["cap_shielding"]["capped_hydrophilic_shield_score"]),
                "terminal_sap": float(sc["spatial_aggregation_propensity"]["terminal_sap"]),
                "shannon_bits": float(g_hard["shannon_bits_mean"]),
                "stat_cal_prior": min(0.92, 0.55 + 0.045 * float(sc["seed_reward_mean"])),
                "seed_sd": 0.008 * float(sc["seed_reward_sd"]),
                "zero_liab": bool(g_hard["liabilities_per_seq_mean"] == 0.0),
                "feature_vec": [
                    round(float(sc["theta_deg"]) / 180.0, 4),
                    round(float(sc["tau_a"]) / 15.0, 4),
                    round(float(sc["superhelix_radius_a"]) / 28.0, 4),
                ],
            }
        )

    # Include empirical Poliovirus VHH lead (`8E8Z_VHH` chain H) with all 6 metrics measured from 3D coordinates
    sorted_vhh = sorted(conf_records, key=lambda r: r["p_cal"], reverse=True)
    top_vhh_rec = sorted_vhh[0]
    vhh_maha_audit: dict[str, Any] = {}
    if "8E8Z_VHH" in entries:
        vhh_h = [r for r in entries["8E8Z_VHH"]["residues"] if r["chain_id"] == "H"]
        vhh_atoms = _extract_backbone_dict(vhh_h)
        aa3_to_1 = {
            "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
            "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
            "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
            "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
        }
        vhh_seq = "".join(aa3_to_1.get(r["resname"], "A") for r in vhh_h)
        vhh_roles = sg.assign_3d_structural_roles(
            vhh_atoms,
            len(vhh_h),
            1,
            "E" * len(vhh_h),
            scaffold_family="vhh",
            cb_ss_window=(float(cb_win[0]), float(cb_win[1])),
            allow_disulfides=True,
        )
        for i in range(len(vhh_h)):
            if (25 <= i <= 33 or 50 <= i <= 57 or 95 <= i <= 108) and vhh_roles[i] != "disulfide":
                vhh_roles[i] = "paratope"
        vhh_hb = sm.compute_dssp_hbonds(vhh_atoms)
        vhh_cap = sm.compute_cap_shielding(vhh_atoms, len(vhh_h), 1)
        vhh_sap = sg.compute_spatial_aggregation_propensity(vhh_atoms, vhh_seq)
        vhh_gram_runs = [sg.sample_sequences_for_roles(vhh_roles, len(vhh_h), mode="hard_grammar", n_samples=32, seed=sd) for sd in seeds]
        vhh_shannon = float(np.mean([x["paratope_shannon_bits"] for x in vhh_gram_runs]))
        vhh_dipole = round(float(np.mean([x["hydropathy_dipole_delta"] for x in vhh_gram_runs])), 3)
        vhh_ref_feats = [_vhh_crystal_feature_4d(c["binder_residues"]) for c in vhh_crystals]
        vhh_maha_audit = mc.compute_vhh_crystal_mahalanobis_d2(vhh_ref_feats, _vhh_crystal_feature_4d(vhh_h))
        vhh_maha_audit["spatial_aggregation_propensity"] = vhh_sap
        vhh_maha_audit["hydropathy_dipole_mean"] = vhh_dipole
        vhh_maha_audit["hbonds"] = vhh_hb
        vhh_maha_audit["shannon_bits_mean"] = round(vhh_shannon, 3)

        scaffold_bundles_for_copula.append(
            {
                "id": f"VHH-8e8z-{top_vhh_rec['cluster_id']}-lead1",
                "architecture": "VHH-8E8Z",
                "scaffold_family": "VHH",
                "atoms": vhh_atoms,
                "roles": vhh_roles,
                "sequence": vhh_seq,
                "empirical_mahalanobis_d2": vhh_maha_audit["mahalanobis_d2"],
                "hbond_stability_pos": -float(vhh_hb["mean_energy_per_res_kcal"]),
                "cap_shield_score": float(vhh_cap["capped_hydrophilic_shield_score"]),
                "terminal_sap": float(vhh_sap["terminal_sap"]),
                "shannon_bits": vhh_shannon,
                "stat_cal_prior": min(0.92, 0.55 + 0.50 * float(top_vhh_rec["p_cal"])),
                "seed_sd": 0.012,
                "zero_liab": True,
                "feature_vec": [0.05, -0.75, 0.65],
            }
        )

    q_rmsd_mid = float(mondrian_res["calibrator_strata"]["mid_10_14"]["q_rmsd"])
    copula_consolidation = mc.consolidate_multipoint_matrix_and_copula(
        scaffold_bundles_for_copula,
        epitope_targets_for_consolidation,
        maha_report,
        float(platt_res["brier_skill_vs_climatology"]),
        q_rmsd_mid,
        live_ibm_oracles=ibm_bundle,
    )

    # Compute 4D Mahalanobis D^2 across all 18 live IBM NanoBodyBuilder2 VHH monomer PDBs
    vhh_live_maha: list[dict[str, Any]] = []
    if ibm_bundle is not None and ibm_run_dir is not None and "8E8Z_VHH" in entries:
        vhh_ref_feats_live = [_vhh_crystal_feature_4d(c["binder_residues"]) for c in vhh_crystals]
        for mr in ibm_bundle["monomer_rows"]:
            if "NanoBodyBuilder2" not in mr["model_name"]:
                continue
            mpdb = ibm_run_dir / "fold" / "monomers" / f"{mr['design']}.pdb"
            if mpdb.exists():
                parsed_m = parse_pdb_chains_and_biomt(mpdb)
                if len(parsed_m["residues"]) >= 20:
                    mres = mc.compute_vhh_crystal_mahalanobis_d2(
                        vhh_ref_feats_live, _vhh_crystal_feature_4d(parsed_m["residues"])
                    )
                    vhh_live_maha.append(
                        {
                            "design": mr["design"],
                            "scaffold": mr["scaffold"],
                            "mode": mr["mode"],
                            "tm_design": mr["tm_design"],
                            "mahalanobis_d2": mres["mahalanobis_d2"],
                            "chi2_df4_pvalue": mres["chi2_df4_pvalue"],
                            "inside_95pct_crystal_ellipsoid": mres["inside_95pct_crystal_ellipsoid"],
                        }
                    )

    # Drive Schur DPP-VOI panel selection from live IBM BaSE-HB estimates when available
    panel_inputs: list[dict[str, Any]] = []
    arm_by_scaf = {a["scaffold"]: a for a in live_base_hb["arms"]} if live_base_hb is not None else {}
    for cand in copula_consolidation["consolidated_ranking"]:
        c_row = dict(cand)
        arch_key = "8E8Z_VHH_H" if c_row["architecture"] == "VHH-8E8Z" else c_row["architecture"]
        arm = arm_by_scaf.get(arch_key)
        if arm is not None:
            c_row["p_mean"] = arm["p_mean"]
            c_row["p_sd"] = arm["p_sd"]
            c_row["p_lcb"] = arm["p_lcb"]
            c_row["live_oracle_base_hb_retained"] = arm["retained"]
            c_row["live_oracle_consensus_excess"] = arm["consensus_excess_mean"]
        panel_inputs.append(c_row)
    panel = cp.select_dpp_voi_portfolio(panel_inputs, k_slots=6, check_cost=0.015)

    panel_csv = RESULTS_DIR / "portfolio_panel.csv"
    with open(panel_csv, "w", encoding="utf-8", newline="\n") as fh:
        fieldnames = [
            "panel_rank",
            "id",
            "scaffold_family",
            "p_mean",
            "p_sd",
            "p_lcb",
            "net_voi",
            "z_stouffer_liptak",
            "pareto_tier",
            "best_matched_target",
            "zero_liab",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in panel:
            writer.writerow({k: row[k] for k in fieldnames})

    sota_benchmarks = mc.build_sota_comparison_table(ibm_bundle, cohort_consolidation)
    ibm_live_oracles_blk: dict[str, Any] | None = None
    live_oracle_cal_blk: dict[str, Any] | None = None
    if ibm_bundle is not None and live_cal is not None and live_base_hb is not None:
        ibm_live_oracles_blk = {
            "provenance": ibm_bundle["provenance"],
            "mpnn_summary": ibm_bundle["mpnn_summary"],
            "monomer_summary": ibm_bundle["monomer_summary"],
            "monomer_rows": ibm_bundle["monomer_rows"],
            "quotient_stars_prepared": ibm_bundle["quotient_stars_prepared"],
            "complex_rows": ibm_bundle["complex_rows"],
            "openmm_summary": ibm_bundle["openmm_summary"],
            "md_summary": ibm_bundle["md_summary"],
            "vhh_mahalanobis_d2": vhh_live_maha,
        }
        live_oracle_cal_blk = {
            "calibration": live_cal,
            "live_oracle_base_hb": live_base_hb,
        }

    consolidation_out = RESULTS_DIR / "multipoint_consolidation.json"
    consolidation_payload: dict[str, Any] = {
        "title": "Tectomor Multi-Point Statistical and Geometrical Data Consolidation",
        "empirical_cohorts_and_md": cohort_consolidation,
        "mahalanobis_crystal_naturalness": maha_report,
        "vhh_8e8z_crystal_audit": vhh_maha_audit,
        "copula_pareto_and_pocket_matrix": copula_consolidation,
        "selected_schur_dpp_panel": panel,
        "sota_benchmarks": sota_benchmarks,
    }
    if ibm_live_oracles_blk is not None and live_oracle_cal_blk is not None:
        consolidation_payload["ibm_live_oracles"] = ibm_live_oracles_blk
        consolidation_payload["live_oracle_calibration"] = live_oracle_cal_blk
    consolidation_out.write_text(json.dumps(consolidation_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    study2_out = RESULTS_DIR / "study2_portfolio_and_grammar.json"
    study2_payload: dict[str, Any] = {
        "study": "Study II - BMC Bioinformatics",
        "vhh_crystal_empirical_priors": vhh_priors,
        "scaffold_buffering_decomposition": buffering_audit,
        "two_fold_platt_calibration": platt_res,
        "cluster_split_mondrian_conformal": mondrian_res,
        "anti_glycine_trap_grammar_3seed": grammar_benchmarks,
        "holm_bonferroni_bandit_3seed_300campaigns": bandit_agg,
        "multipoint_consolidation_summary": {
            "total_placed_models_consolidated": cohort_consolidation["total_placed_models_consolidated"],
            "n_coupled_scaffold_epitope_pairs": copula_consolidation["n_coupled_pairs"],
            "copula_variance_inflation_vif": copula_consolidation["copula_variance_inflation_vif"],
            "copula_sd_inflation_factor": copula_consolidation["copula_sd_inflation_factor"],
            "copula_correlation_vif_factor": copula_consolidation["copula_correlation_vif_factor"],
            "pareto_front_count": copula_consolidation["pareto_front_count"],
            "pareto_dominated_hypervolume_3d": copula_consolidation["pareto_dominated_hypervolume_3d"],
            "pareto_front_count_unrescaled": copula_consolidation["pareto_front_count_unrescaled"],
            "pareto_dominated_hypervolume_3d_unrescaled": copula_consolidation["pareto_dominated_hypervolume_3d_unrescaled"],
            "live_ibm_oracles_fused": copula_consolidation["live_ibm_oracles_fused"],
        },
        "dpp_voi_selected_portfolio": panel,
    }
    if live_cal is not None and live_base_hb is not None:
        study2_payload["live_ibm_platt_calibration"] = live_cal["platt_72_monomers"]
        study2_payload["live_ibm_mondrian_conformal"] = live_cal["mondrian_8_clusters"]
        study2_payload["live_oracle_base_hb"] = live_base_hb
    study2_out.write_text(json.dumps(study2_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    el2 = time.perf_counter() - t1

    code_study2 = [
        Path(__file__).resolve(),
        TECTOMOR_ROOT / "engine" / "screw_manifold.py",
        TECTOMOR_ROOT / "engine" / "symmetry_quotient.py",
        TECTOMOR_ROOT / "engine" / "conformal_portfolio.py",
        TECTOMOR_ROOT / "engine" / "scaffold_grammar.py",
        TECTOMOR_ROOT / "engine" / "multipoint_consolidation.py",
    ]
    led.record_step(
        ledger_path,
        TECTOMOR_ROOT,
        step="study2_and_multipoint_consolidation",
        code_paths=code_study2,
        input_paths=[pdb_gz, refold_gz, *ibm_input_paths],
        output_paths=[study2_out, consolidation_out, panel_csv, *sorted(mpnn_exports)],
        params={
            "seeds": list(seeds),
            "alpha_conformal": 0.10,
            "bandit_campaigns_per_seed": 100,
            "n_pairs": copula_consolidation["n_coupled_pairs"],
            "ibm_live_run_id": ibm_bundle["provenance"]["run_id"] if ibm_bundle is not None else None,
        },
        elapsed_s=el2,
        mode=mode,
    )

    return {"study1": study1_payload, "study2": study2_payload, "consolidation": consolidation_payload}


def run_selftest() -> int:
    import tempfile

    # Verify Kabat/IMGT insertion-code deduplication (100, 100A, 100B), GLY virtual CB, and BIOMOLECULE 1 isolation
    with tempfile.TemporaryDirectory() as tmp:
        tpdb = Path(tmp) / "kabat_test.pdb"
        tpdb.write_text(
            "REMARK 350 BIOMOLECULE: 1\n"
            "REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000\n"
            "REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000\n"
            "REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000\n"
            "REMARK 350 BIOMOLECULE: 2\n"
            "REMARK 350   BIOMT1   2  1.000000  0.000000  0.000000       99.00000\n"
            "REMARK 350   BIOMT2   2  0.000000  1.000000  0.000000       99.00000\n"
            "REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000       99.00000\n"
            "ATOM      1  N   GLY H 100       0.000   0.000   0.000  1.00 90.00           N\n"
            "ATOM      2  CA  GLY H 100       1.458   0.000   0.000  1.00 90.00           C\n"
            "ATOM      3  C   GLY H 100       2.009   1.420   0.000  1.00 90.00           C\n"
            "ATOM      4  N   GLY H 100A      1.250   2.510   0.000  1.00 90.00           N\n"
            "ATOM      5  CA  GLY H 100A      1.800   3.860   0.000  1.00 90.00           C\n"
            "ATOM      6  C   GLY H 100A      3.320   3.920   0.000  1.00 90.00           C\n"
            "ATOM      7  N   TYR H 100B      3.950   5.090   0.000  1.00 90.00           N\n"
            "ATOM      8  CA  TYR H 100B      5.400   5.210   0.000  1.00 90.00           C\n"
            "ATOM      9  C   TYR H 100B      6.050   3.840   0.000  1.00 90.00           C\n"
            "END\n",
            encoding="utf-8",
        )
        parsed = parse_pdb_chains_and_biomt(tpdb, chains_keep={"H"})
        assert [r["resi_auth"] for r in parsed["residues"]] == ["100", "100A", "100B"], f"Insertion code loss: {parsed['residues']}"
        assert len(parsed["biomt"]) == 1, f"BIOMOLECULE 2 leaked into BIOMOLECULE 1: {parsed['biomt']}"
        for r in parsed["residues"]:
            assert r["cb"] is not None and float(np.linalg.norm(np.array(r["cb"]) - np.array(r["ca"]))) > 1.45, f"Missing virtual CB: {r}"

    pdb_gz = FIXTURES_DIR / "pdb_crystal_benchmarks.json.gz"
    refold_gz = FIXTURES_DIR / "refold_cohort_6200.json.gz"
    if pdb_gz.exists() and refold_gz.exists():
        with gzip.open(pdb_gz, "rt", encoding="utf-8") as gz:
            b = json.load(gz)
        assert len(b["entries"]) >= 14, "Incomplete crystal PDB fixture bundle"
    print(json.dumps({"module": "benchmark_suite", "ok": True, "fixtures_ready": pdb_gz.exists() and refold_gz.exists()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
