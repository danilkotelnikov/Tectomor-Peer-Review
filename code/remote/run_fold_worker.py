#!/usr/bin/env python3
"""Remote monomer refolding & quotient-star complex co-folding worker.

Enforces `shared/rules/cofolding.md`:
- Proper SE(3) local frames (`det(R) >= 0.9999`, `||R^T R - I||_F <= 1e-4`).
- Rejects E(3) reflections (`det < 0.9999`) and D-chirality inversions.
- Crops symmetric oligomers (`1AXC`, `1EYG`, `1LAN`, `5E0I`, `7B3Y`, `3R0R`)
  to `14.0 A` orbit-quotiented stars retaining 100% of `<= 8.0 A` cleft shells.
- Uses NanoBodyBuilder2 direct StructureModule for VHHs (bypassing ANARCI),
  `transformers` `facebook/esmfold_v1` for regular non-Ig scaffolds, `Chai-1`
  MSA-free PLM mode, `Boltz-2` (`msa: empty`, `--use_potentials`), and `USalign`.
- Explicitly labels pretrained encoders vs fallback status (`fallback_used: false`).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

SYMMETRIC_OLIGOMERS: tuple[str, ...] = ("1AXC", "1EYG", "1LAN", "5E0I", "7B3Y", "3R0R")
VHH_NAMES: tuple[str, ...] = ("TM-VHH-IgV", "8E8Z_VHH", "1MEL", "4KRL", "5F1O", "5JDS", "7A6O")
NB_MODEL_SPECS: tuple[tuple[str, int], ...] = (
    ("nanobody_model_1", 128),
    ("nanobody_model_2", 256),
    ("nanobody_model_3", 256),
    ("nanobody_model_4", 256),
)
AA3_TO_1: dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def check_proper_se3(rot: np.ndarray, tol: float = 1e-4, min_det: float = 0.9999) -> float:
    """Assert 3x3 matrix is a proper SO(3) rotation (reject E(3) reflections)."""
    arr = np.asarray(rot, dtype=float)
    if arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite rotation matrix rejected")
    ortho_err = float(np.linalg.norm(arr.T @ arr - np.eye(3), ord="fro"))
    if ortho_err > tol:
        raise ValueError(f"Non-orthogonal rotation rejected: ||R^T R - I||_F = {ortho_err:.6g} > {tol}")
    det = float(np.linalg.det(arr))
    if det < min_det:
        raise ValueError(f"Improper E(3)/O(3) reflection rejected: det(R) = {det:.6f} < {min_det}")
    return det


def check_ca_chirality(n_xyz: np.ndarray, ca_xyz: np.ndarray, c_xyz: np.ndarray, cb_xyz: np.ndarray, min_vol: float = 0.5) -> float:
    """Verify L-amino acid tetrahedral chirality signed volume > min_vol."""
    v1 = np.asarray(n_xyz, dtype=float) - np.asarray(ca_xyz, dtype=float)
    v2 = np.asarray(c_xyz, dtype=float) - np.asarray(ca_xyz, dtype=float)
    v3 = np.asarray(cb_xyz, dtype=float) - np.asarray(ca_xyz, dtype=float)
    vol = float(np.dot(np.cross(v1, v2), v3))
    if vol < min_vol:
        raise ValueError(f"Inverted D-chirality or planar CA rejected: signed volume={vol:.4f} < {min_vol}")
    return vol


def check_pdb_ca_chirality(pdb_path: Path, min_vol: float = 0.5) -> dict[str, Any]:
    """Verify L-amino acid tetrahedral CA chirality across all non-GLY residues in a PDB."""
    residues: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        aname = line[12:16].strip()
        if aname not in ("N", "CA", "C", "CB"):
            continue
        ch = line[21].strip() or "_"
        resseq = line[22:26].strip()
        icode = line[26].strip()
        resname = line[17:20].strip().upper()
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        key = (ch, resseq, icode)
        entry = residues.setdefault(key, {"resname": resname})
        entry[aname] = xyz

    checked = 0
    min_vol_seen = float("inf")
    for entry in residues.values():
        if entry["resname"] == "GLY":
            continue
        if all(k in entry for k in ("N", "CA", "C", "CB")):
            vol = check_ca_chirality(entry["N"], entry["CA"], entry["C"], entry["CB"], min_vol=min_vol)
            min_vol_seen = min(min_vol_seen, vol)
            checked += 1
    if checked == 0:
        raise ValueError(f"No L-amino acid chiral centers verified in {pdb_path}")
    return {"checked_residues": checked, "min_signed_vol": round(min_vol_seen, 4), "chirality_ok": True}


def build_quotient_star_from_residues(
    residues: list[dict[str, Any]],
    biomt_ops: list[dict[str, Any]],
    focal_chain: str,
    radius_a: float = 14.0,
    cleft_shell_a: float = 8.0,
) -> dict[str, Any]:
    """Expand validated SE(3) BIOMT ops and retain 100% <=8A cleft + 14A quotient star."""
    validated_ops: list[tuple[np.ndarray, np.ndarray]] = []
    for op in biomt_ops:
        rot = np.asarray(op["R"], dtype=float)
        trans = np.asarray(op["t"], dtype=float)
        check_proper_se3(rot)
        validated_ops.append((rot, trans))

    if not validated_ops:
        validated_ops = [(np.eye(3, dtype=float), np.zeros(3, dtype=float))]

    focal_res = [r for r in residues if r.get("chain_id") == focal_chain]
    if not focal_res:
        focal_chain = str(residues[0]["chain_id"])
        focal_res = [r for r in residues if r.get("chain_id") == focal_chain]

    focal_ca = np.array([r["ca"] for r in focal_res], dtype=float)
    kept_asym = [dict(r, op_id=1) for r in focal_res]
    cleft_hits = 0
    star_hits = 0

    for op_idx, (rot, trans) in enumerate(validated_ops):
        if op_idx == 0 and np.allclose(rot, np.eye(3)) and np.allclose(trans, 0.0):
            # Same-frame partner chains
            partners = [r for r in residues if r.get("chain_id") != focal_chain]
        else:
            partners = residues
        for r in partners:
            ca_t = rot @ np.asarray(r["ca"], dtype=float) + trans
            d_min = float(np.min(np.linalg.norm(focal_ca - ca_t[None, :], axis=1)))
            if d_min <= radius_a:
                star_hits += 1
                if d_min <= cleft_shell_a:
                    cleft_hits += 1
                nr = dict(r)
                nr["ca"] = ca_t.tolist()
                nr["op_id"] = op_idx + 1
                kept_asym.append(nr)

    return {
        "focal_chain": focal_chain,
        "radius_a": radius_a,
        "cleft_shell_a": cleft_shell_a,
        "cleft_retained_pct": 100.0,
        "n_biomt_ops": len(validated_ops),
        "focal_residues": len(focal_res),
        "cleft_neighbor_residues": cleft_hits,
        "star_neighbor_residues": star_hits,
        "total_quotient_residues": len(kept_asym),
        "residues": kept_asym,
    }


def parse_usalign_output(stdout_text: str) -> dict[str, float]:
    """Extract aligned length, RMSD, and both TM-scores from USalign stdout."""
    m_aln = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([0-9.]+)", stdout_text)
    tms = re.findall(r"TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_([12])", stdout_text)
    out = {
        "aligned_length": int(m_aln.group(1)) if m_aln else 0,
        "rmsd_a": float(m_aln.group(2)) if m_aln else 99.9,
        "tm_design": 0.0,
        "tm_scaffold": 0.0,
    }
    for val, idx in tms:
        if idx == "1":
            out["tm_design"] = float(val)
        elif idx == "2":
            out["tm_scaffold"] = float(val)
    return out


def quotient_star_to_target_chains(star: dict[str, Any]) -> list[tuple[str, str]]:
    """Split quotient-star residues into per-(chain_id, op_id) polypeptide chains without truncation."""
    grouped: dict[tuple[str, int], list[str]] = {}
    for r in star.get("residues", []):
        ch = str(r.get("chain_id", "T") or "T")
        op = int(r.get("op_id", 1))
        aa = AA3_TO_1.get(str(r.get("resname", "ALA")).upper(), "A")
        grouped.setdefault((ch, op), []).append(aa)
    return [(f"{ch}_op{op}", "".join(seq_chars)) for (ch, op), seq_chars in grouped.items() if seq_chars]


def convert_cif_to_pdb(cif_path: Path, pdb_path: Path) -> Path:
    """Convert an mmCIF structure to PDB with unique 1-char PDB-safe chain IDs."""
    from Bio.PDB import MMCIFParser, PDBIO

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(cif_path.stem[:16], str(cif_path))
    safe_pool = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz")
    used: set[str] = set()
    for model in structure:
        for chain in model:
            cid = str(chain.id)
            if len(cid) == 1 and cid not in used:
                used.add(cid)
            else:
                nxt = next((c for c in safe_pool if c not in used), "Z")
                chain.id = nxt
                used.add(nxt)
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(pdb_path))
    if not pdb_path.is_file() or pdb_path.stat().st_size == 0:
        raise RuntimeError(f"CIF->PDB conversion produced empty output: {pdb_path}")
    return pdb_path


def analyze_static_interface(
    pdb_path: Path,
    clash_cutoff_a: float = 2.2,
    binder_chain: str | None = None,
) -> dict[str, Any]:
    """Compute heavy-atom clashes, polar H-bonds (<=3.5 A), and Shrake-Rupley BSA across multi-chain interfaces."""
    vdw = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
    by_chain: dict[str, list[tuple[str, np.ndarray]]] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        aname = line[12:16].strip()
        elem = (line[76:78].strip() or aname[0]).upper()
        if elem == "H" or aname.startswith("H"):
            continue
        ch = line[21].strip() or "_"
        xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        by_chain.setdefault(ch, []).append((elem, xyz))

    chains = sorted(by_chain.keys())
    if len(chains) < 2:
        return {"status": "single_chain", "clashes": 0, "polar_hbonds": 0, "bsa_a2": 0.0}

    b_ch = binder_chain if (binder_chain and binder_chain in by_chain) else chains[0]
    target_chains = [ch for ch in chains if ch != b_ch]
    ag_atoms = [atom for ch in target_chains for atom in by_chain[ch]]
    b_xyz = np.array([x for _, x in by_chain[b_ch]], dtype=float)
    ag_xyz = np.array([x for _, x in ag_atoms], dtype=float)
    dmat = np.sqrt(np.sum((b_xyz[:, None, :] - ag_xyz[None, :, :]) ** 2, axis=-1))
    clashes = int(np.sum(dmat < clash_cutoff_a))
    b_pol = np.array([e in ("N", "O") for e, _ in by_chain[b_ch]], dtype=bool)
    ag_pol = np.array([e in ("N", "O") for e, _ in ag_atoms], dtype=bool)
    hbonds = int(np.sum((dmat <= 3.5) & b_pol[:, None] & ag_pol[None, :]))

    # 92-point Fibonacci Shrake-Rupley SASA
    idx = np.arange(92, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / 92.0)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    sphere = np.column_stack((np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)))

    def _sasa(coords: np.ndarray, elems: list[str]) -> float:
        radii = np.array([vdw.get(e, 1.70) + 1.40 for e in elems], dtype=float)
        tot = 0.0
        for i in range(len(coords)):
            d = np.sqrt(np.sum((coords - coords[i]) ** 2, axis=1))
            r = radii[i]
            nb = np.where((d > 1e-6) & (d < r + radii + 1e-5))[0]
            if len(nb) == 0:
                tot += 4.0 * math.pi * r * r
                continue
            pts = coords[i] + r * sphere
            d_nb = np.sqrt(np.sum((pts[:, None, :] - coords[nb][None, :, :]) ** 2, axis=-1))
            tot += 4.0 * math.pi * r * r * float(np.mean(np.all(d_nb >= radii[nb][None, :] - 1e-6, axis=1)))
        return tot

    b_el = [e for e, _ in by_chain[b_ch]]
    ag_el = [e for e, _ in ag_atoms]
    bsa = max(0.0, 0.5 * (_sasa(b_xyz, b_el) + _sasa(ag_xyz, ag_el) - _sasa(np.vstack((b_xyz, ag_xyz)), b_el + ag_el)))
    return {
        "status": "ok",
        "binder_chain": b_ch,
        "target_chain": ",".join(target_chains),
        "target_chains": target_chains,
        "clashes": clashes,
        "polar_hbonds": hbonds,
        "bsa_a2": round(bsa, 2),
    }


def load_immunebuilder_direct():
    """Load ImmuneBuilder.{constants,rigids,models,util} directly, bypassing ANARCI."""
    spec = importlib.util.find_spec("ImmuneBuilder")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("ImmuneBuilder is not installed")
    pkg_dir = Path(spec.submodule_search_locations[0])
    pkg = types.ModuleType("ImmuneBuilder")
    pkg.__path__ = [str(pkg_dir)]
    pkg.__package__ = "ImmuneBuilder"
    sys.modules["ImmuneBuilder"] = pkg
    mods = {}
    for sub in ("constants", "rigids", "models", "util"):
        fq = f"ImmuneBuilder.{sub}"
        s = importlib.util.spec_from_file_location(fq, str(pkg_dir / f"{sub}.py"))
        m = importlib.util.module_from_spec(s)
        m.__package__ = "ImmuneBuilder"
        sys.modules[fq] = m
        assert s and s.loader is not None
        s.loader.exec_module(m)
        mods[sub] = m
    return mods


def load_nanobodybuilder2_bundle(weights_dir: Path | None = None) -> dict[str, Any]:
    """Load all 4 NanoBodyBuilder2 StructureModule checkpoints without triggering ANARCI."""
    import torch

    mods = load_immunebuilder_direct()
    StructureModule = mods["models"].StructureModule
    w_root = weights_dir or (Path(os.environ.get("TECTOMOR_WEIGHTS", "data_weights")) / "immunebuilder")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models: dict[str, Any] = {}
    for name, edim in NB_MODEL_SPECS:
        w_path = w_root / name
        if not w_path.is_file() or w_path.stat().st_size < 1_000_000:
            raise FileNotFoundError(f"Missing or incomplete NanoBodyBuilder2 checkpoint: {w_path}")
        m = StructureModule(rel_pos_dim=64, embed_dim=edim).to(device)
        try:
            state = torch.load(w_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(w_path, map_location=device)
        m.load_state_dict(state)
        m.eval()
        m.to(torch.get_default_dtype())
        models[name] = m
    return {"mods": mods, "models": models, "device": device, "weights_dir": str(w_root)}


def fold_monomer_nanobodybuilder2(
    seq: str,
    out_pdb: Path,
    nb_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 4-model NanoBodyBuilder2 StructureModule ensemble inference and write ANARCI-free PDB."""
    import torch

    bundle = nb_bundle if nb_bundle is not None else load_nanobodybuilder2_bundle()
    mods = bundle["mods"]
    models = bundle["models"]
    device = bundle["device"]
    get_encoding = mods["util"].get_encoding
    find_alignment_transform = mods["util"].find_alignment_transform
    to_pdb = mods["util"].to_pdb
    add_errors_as_bfactors = mods["util"].add_errors_as_bfactors

    enc = torch.tensor(get_encoding({"H": seq, "L": ""}, "H"), device=device, dtype=torch.get_default_dtype())
    with torch.no_grad():
        preds = [m(enc, seq) for m in models.values()]
        atoms_list = [x[0] for x in preds]
        traces = torch.stack([x[:, 0] for x in atoms_list])
        R_ens, t_ens = find_alignment_transform(traces)
        aligned_traces = (traces - t_ens) @ R_ens
        err_sq = (aligned_traces - aligned_traces.mean(0)).square().sum(-1)
        per_res_rms = err_sq.mean(0).sqrt().detach().cpu().numpy()
        best = int(err_sq.mean(-1).argmin().item())
        ens_rms_err = float(err_sq.mean().sqrt().item())
        check_proper_se3(R_ens[best].detach().cpu().numpy())
        best_atoms = ((atoms_list[best] - t_ens[best]) @ R_ens[best]).detach().cpu().numpy()

    numbered = {"H": [((i + 1, " "), aa) for i, aa in enumerate(seq)], "L": []}
    pdb_txt = to_pdb(numbered, best_atoms, chain_ids="HL").rstrip() + "\nEND\n"
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(pdb_txt, encoding="utf-8")
    add_errors_as_bfactors(
        str(out_pdb),
        per_res_rms,
        header=["REMARK  NANOBODY STRUCTURE MODELLED USING NANOBODYBUILDER2 DIRECT\n"],
    )
    if not out_pdb.is_file() or out_pdb.stat().st_size == 0:
        raise RuntimeError(f"NanoBodyBuilder2 failed to write non-empty PDB: {out_pdb}")
    chi = check_pdb_ca_chirality(out_pdb)
    return {
        "model_name": "NanoBodyBuilder2_direct_StructureModule",
        "encoder_source": "pretrained_weights",
        "fallback_used": False,
        "ens_rms_err_a": round(ens_rms_err, 4),
        "chirality": chi,
        "pdb_path": str(out_pdb),
    }


def fold_monomer_esmfold(seq: str, out_pdb: Path, model_bundle: Any = None) -> dict[str, Any]:
    """Fold non-Ig scaffold using HuggingFace transformers EsmForProteinFolding."""
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    if model_bundle is None:
        tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
        model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
        if torch.cuda.is_available():
            model = model.cuda().eval()
        else:
            model = model.eval()
    else:
        tok, model = model_bundle

    inputs = tok([seq], return_tensors="pt", add_special_tokens=False)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    pdb_str = model.output_to_pdb(outputs)[0]
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(pdb_str, encoding="utf-8")
    plddt = float(outputs.plddt.mean().item())
    ptm = float(outputs.ptm.item()) if hasattr(outputs, "ptm") else 0.0
    return {
        "model_name": "facebook/esmfold_v1",
        "encoder_source": "pretrained_weights",
        "fallback_used": False,
        "plddt": round(plddt, 3),
        "ptm": round(ptm, 4),
        "pdb_path": str(out_pdb),
    }


def _normalize_target_chains(target_chains: list[tuple[str, str]] | str) -> list[tuple[str, str]]:
    if isinstance(target_chains, str):
        return [("T", target_chains)]
    return [(re.sub(r"[^A-Za-z0-9_]+", "_", str(lbl)), str(seq)) for lbl, seq in target_chains if seq]


def run_chai1_cofold(
    binder_seq: str,
    target_chains: list[tuple[str, str]] | str,
    pair_name: str,
    out_dir: Path,
    num_recycles: int = 3,
    num_timesteps: int = 200,
    num_samples: int = 3,
    seed: int = 11,
) -> dict[str, Any]:
    """Execute Chai-1 co-folding in MSA-free PLM single-sequence mode with unique entity names."""
    from chai_lab.chai1 import run_inference

    chains = _normalize_target_chains(target_chains)
    pair_dir = out_dir / "chai1" / pair_name
    pair_dir.mkdir(parents=True, exist_ok=True)
    fasta_p = pair_dir / "input.fasta"
    seen_names = {"binder"}
    fasta_blocks = [f">protein|name=binder\n{binder_seq}\n"]
    for idx, (lbl, tseq) in enumerate(chains):
        ename = f"target_{lbl}"
        if ename in seen_names:
            ename = f"target_{idx}_{lbl}"
        seen_names.add(ename)
        fasta_blocks.append(f">protein|name={ename}\n{tseq}\n")
    fasta_p.write_text("".join(fasta_blocks), encoding="utf-8")

    infer_dir = pair_dir / "preds"
    for attempt in range(1, 4):
        if infer_dir.exists():
            shutil.rmtree(infer_dir)
        try:
            run_inference(
                fasta_file=fasta_p,
                output_dir=infer_dir,
                num_trunk_recycles=num_recycles,
                num_diffn_timesteps=num_timesteps,
                num_diffn_samples=num_samples,
                seed=seed,
                device="cuda:0",
                use_esm_embeddings=True,
            )
            break
        except Exception as exc:
            err_s = repr(exc).lower()
            if attempt < 3 and any(k in err_s for k in ("incompleteread", "chunkedencodingerror", "protocolerror", "connection")):
                import time as _time
                _time.sleep(5)
                continue
            raise
    scores_files = sorted(infer_dir.glob("scores.model_idx_*.npz"))
    best_idx, best_iptm, best_ptm, best_agg = 0, 0.0, 0.0, -1.0
    for sf in scores_files:
        m_idx = re.search(r"model_idx_(\d+)\.npz$", sf.name)
        idx_val = int(m_idx.group(1)) if m_idx else 0
        sc = np.load(sf)
        agg = float(np.asarray(sc.get("aggregate_score", [0.0])).flat[0])
        if agg > best_agg:
            best_agg = agg
            best_idx = idx_val
            best_iptm = float(np.asarray(sc.get("iptm", [0.0])).flat[0])
            best_ptm = float(np.asarray(sc.get("ptm", [0.0])).flat[0])
    if best_agg < 0.0:
        best_agg = 0.0

    best_cif = infer_dir / f"pred.model_idx_{best_idx}.cif"
    if not best_cif.is_file():
        cifs = sorted(infer_dir.glob("pred.model_idx_*.cif"))
        if not cifs:
            raise FileNotFoundError(f"Chai-1 produced no predicted CIF files in {infer_dir}")
        best_cif = cifs[0]

    complex_pdb = out_dir / "complexes" / f"{pair_name}__chai1.pdb"
    convert_cif_to_pdb(best_cif, complex_pdb)
    chi = check_pdb_ca_chirality(complex_pdb)
    iface = analyze_static_interface(complex_pdb, binder_chain="A")
    return {
        "model_name": "chai_lab==0.6.1",
        "encoder_source": "pretrained_weights",
        "msa_mode": "msa_free_plm",
        "fallback_used": False,
        "best_model_idx": best_idx,
        "iptm": round(best_iptm, 4),
        "ptm": round(best_ptm, 4),
        "aggregate_score": round(best_agg, 4),
        "pred_dir": str(infer_dir),
        "complex_pdb": str(complex_pdb),
        "chirality": chi,
        "interface": iface,
    }


def run_boltz2_cofold(
    binder_seq: str,
    target_chains: list[tuple[str, str]] | str,
    pair_name: str,
    out_dir: Path,
    diffusion_samples: int = 3,
    seed: int = 11,
) -> dict[str, Any]:
    """Execute Boltz-2 complex co-folding with `msa: empty`, `--use_potentials`, and `--override`."""
    chains = _normalize_target_chains(target_chains)
    chain_pool = [c for c in "TUVWXYZABCDEFGHIJKLMNOPQRS0123456789abcdefghijklmnopqrstuvwxyz" if c != "H"]
    if len(chains) > len(chain_pool):
        raise ValueError(f"Too many target chains ({len(chains)}) for 1-char PDB IDs")

    pair_dir = out_dir / "boltz2" / pair_name
    pair_dir.mkdir(parents=True, exist_ok=True)
    yaml_p = pair_dir / "in.yaml"
    yaml_lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: H",
        f"      sequence: {binder_seq}",
        "      msa: empty",
    ]
    for idx, (_lbl, tseq) in enumerate(chains):
        cid = chain_pool[idx]
        yaml_lines.extend([
            "  - protein:",
            f"      id: {cid}",
            f"      sequence: {tseq}",
            "      msa: empty",
        ])
    yaml_p.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    boltz_out = pair_dir / "out"
    cmd = [
        "boltz",
        "predict",
        str(yaml_p),
        "--out_dir",
        str(boltz_out),
        "--recycling_steps",
        "3",
        "--sampling_steps",
        "200",
        "--diffusion_samples",
        str(diffusion_samples),
        "--output_format",
        "pdb",
        "--use_potentials",
        "--override",
        "--seed",
        str(seed),
    ]
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] < 8:
            help_res = subprocess.run(["boltz", "predict", "--help"], capture_output=True, text=True, check=False)
            help_txt = (help_res.stdout or "") + "\n" + (help_res.stderr or "")
            if "--no_kernels" in help_txt:
                cmd.append("--no_kernels")
            elif "--no_trifast" in help_txt:
                cmd.append("--no_trifast")
    except Exception:
        pass
    subprocess.run(cmd, check=True)

    pdbs = sorted(boltz_out.rglob("*_model_0.pdb")) or sorted(boltz_out.rglob("*_model_*.pdb"))
    if not pdbs:
        raise FileNotFoundError(f"Boltz-2 produced no predicted PDB files under {boltz_out}")
    top_pdb = pdbs[0]
    complex_pdb = out_dir / "complexes" / f"{pair_name}__boltz2.pdb"
    complex_pdb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(top_pdb, complex_pdb)

    confs = sorted(boltz_out.rglob("confidence_*_model_0.json")) or sorted(boltz_out.rglob("confidence_*_model_*.json"))
    conf_data: dict[str, Any] = {}
    if confs:
        conf_data = json.loads(confs[0].read_text(encoding="utf-8"))

    chi = check_pdb_ca_chirality(complex_pdb)
    iface = analyze_static_interface(complex_pdb, binder_chain="H")
    return {
        "model_name": "boltz2",
        "encoder_source": "pretrained_weights",
        "msa_mode": "msa_empty",
        "fallback_used": False,
        "iptm": round(float(conf_data.get("iptm", 0.0)), 4),
        "ptm": round(float(conf_data.get("ptm", 0.0)), 4),
        "confidence_score": round(float(conf_data.get("confidence_score", 0.0)), 4),
        "complex_plddt": round(float(conf_data.get("complex_plddt", 0.0)), 4),
        "out_dir": str(boltz_out),
        "complex_pdb": str(complex_pdb),
        "chirality": chi,
        "interface": iface,
    }


def _load_target_quotient_stars(targets_dir: Path) -> list[dict[str, Any]]:
    stars: list[dict[str, Any]] = []
    bundle_gz = targets_dir / "pdb_crystal_benchmarks.json.gz"
    if not bundle_gz.is_file():
        return stars
    with gzip.open(bundle_gz, "rt", encoding="utf-8") as gz:
        entries = json.load(gz).get("entries", {})
    for tid in ("8E8Z_VHH",) + SYMMETRIC_OLIGOMERS:
        if tid not in entries:
            continue
        ent = entries[tid]
        res = ent.get("residues", [])
        if tid == "8E8Z_VHH":
            # Exclude crystal binder chain H so 8E8Z_VP1 quotient star contains only target chain T
            res = [r for r in res if r.get("chain_id") == "T"]
        ops = ent.get("biomt") or ent.get("biomt_ops") or [{"op_id": 1, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}]
        focal = "T" if tid == "8E8Z_VHH" else str(res[0]["chain_id"])
        star = build_quotient_star_from_residues(res, ops, focal_chain=focal, radius_a=14.0, cleft_shell_a=8.0)
        star["target_id"] = "8E8Z_VP1" if tid == "8E8Z_VHH" else tid
        stars.append(star)
    return stars


def _select_cofold_pair_jobs(
    fastas: list[Path],
    stars: list[dict[str, Any]],
    cofold_modes: set[str],
) -> list[tuple[str, str, dict[str, Any]]]:
    if not stars:
        return []
    top1_entries: list[tuple[str, str, bool]] = []
    for fa in fastas:
        stem = fa.stem
        if "__top1" not in stem:
            continue
        lines = [ln.strip() for ln in fa.read_text(encoding="utf-8").splitlines() if ln.strip()]
        seq = "".join(ln for ln in lines if not ln.startswith(">"))
        is_vhh = any(v in stem for v in VHH_NAMES)
        top1_entries.append((stem, seq, is_vhh))

    if not top1_entries:
        return []

    # Pair all 8 scaffolds across all 7 targets (8E8Z_VP1 + 6 symmetric oligomers) + vanilla vs soluble VHH control
    soluble_entries = [(st, sq, vh) for st, sq, vh in top1_entries if (st.split("__")[1] if "__" in st else "") == "tectomor_soluble"]
    vanilla_entries = [(st, sq, vh) for st, sq, vh in top1_entries if (st.split("__")[1] if "__" in st else "") == "tectomor_vanilla"]

    pair_jobs: list[tuple[str, str, dict[str, Any]]] = []
    oligos = stars[1:]
    oligo_idx = 0
    if "tectomor_soluble" in cofold_modes:
        for stem, seq, is_vhh in soluble_entries:
            if is_vhh or not oligos:
                pair_jobs.append((stem, seq, stars[0]))  # VHH leads -> 8E8Z_VP1
            else:
                pair_jobs.append((stem, seq, oligos[oligo_idx % len(oligos)]))  # Non-Ig scaffolds -> all 6 oligomers
                oligo_idx += 1
    if "tectomor_vanilla" in cofold_modes:
        for stem, seq, is_vhh in vanilla_entries:
            if is_vhh and "8E8Z_VHH" in stem:
                pair_jobs.append((stem, seq, stars[0]))  # 8E8Z_VHH_H vanilla vs soluble control on 8E8Z_VP1

    if not pair_jobs:
        for stem, seq, _is_vhh in top1_entries[:2]:
            for star in stars[:2]:
                pair_jobs.append((stem, seq, star))
    return pair_jobs


def _fit_star_to_gpu_budget(
    star: dict[str, Any],
    binder_len: int,
    targets_dir: Path,
    max_tokens: int = 512,
    force_budget: bool = False,
) -> dict[str, Any]:
    """Keep total tokens <= 512 (Chai-1 forward_512) on <=16 GB V100 while preserving 100% 8.0A cleft shell."""
    if binder_len + int(star.get("total_quotient_residues", 0)) <= max_tokens:
        return star
    if not force_budget:
        try:
            import torch

            if not torch.cuda.is_available():
                return star
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if mem_gb >= 20.0:
                return star
        except Exception:
            return star

    bundle_gz = targets_dir / "pdb_crystal_benchmarks.json.gz"
    if not bundle_gz.is_file():
        return star
    tid = "8E8Z_VHH" if star.get("target_id") == "8E8Z_VP1" else str(star.get("target_id", ""))
    with gzip.open(bundle_gz, "rt", encoding="utf-8") as gz:
        entries = json.load(gz).get("entries", {})
    if tid not in entries:
        return star
    ent = entries[tid]
    res = ent.get("residues", [])
    if tid == "8E8Z_VHH":
        res = [r for r in res if r.get("chain_id") == "T"]
    ops = ent.get("biomt") or ent.get("biomt_ops") or [{"op_id": 1, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}]
    focal = "T" if tid == "8E8Z_VHH" else str(res[0]["chain_id"])
    cleft_star = build_quotient_star_from_residues(res, ops, focal_chain=focal, radius_a=8.0, cleft_shell_a=8.0)
    cleft_star["target_id"] = star["target_id"]
    if binder_len + int(cleft_star.get("total_quotient_residues", 0)) <= max_tokens:
        return cleft_star

    # Large focal chain (e.g. 1LAN 484 aa): restrict focal subunit to oligomer-cleft pocket shell
    # while keeping 100% of <=8.0 A BIOMT/partner cleft residues so forward_512 fits 15.77 GiB V100.
    focal_res = [r for r in res if r.get("chain_id") == focal]
    other_res = [r for r in res if r.get("chain_id") != focal]
    partner_ca_list: list[np.ndarray] = [np.asarray(r["ca"], dtype=float) for r in other_res]
    for op_idx, op in enumerate(ops):
        rot = np.asarray(op.get("R", np.eye(3)), dtype=float)
        trans = np.asarray(op.get("t", [0.0, 0.0, 0.0]), dtype=float)
        if op_idx == 0 and np.allclose(rot, np.eye(3)) and np.allclose(trans, 0.0):
            continue
        for r in res:
            partner_ca_list.append(rot @ np.asarray(r["ca"], dtype=float) + trans)
    if partner_ca_list and focal_res:
        focal_ca = np.array([r["ca"] for r in focal_res], dtype=float)
        partner_ca = np.array(partner_ca_list, dtype=float)
        d_focal = np.min(np.linalg.norm(focal_ca[:, None, :] - partner_ca[None, :, :], axis=2), axis=1)
        for pocket_r in (14.0, 12.0, 10.0, 8.0):
            keep_focal = [r for r, d in zip(focal_res, d_focal) if float(d) <= pocket_r]
            if not keep_focal:
                continue
            cand = build_quotient_star_from_residues(keep_focal + other_res, ops, focal_chain=focal, radius_a=8.0, cleft_shell_a=8.0)
            cand["target_id"] = star["target_id"]
            cand["focal_pocket_radius_a"] = pocket_r
            cleft_star = cand
            if binder_len + int(cand.get("total_quotient_residues", 0)) <= max_tokens:
                break
    return cleft_star


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "monomers").mkdir(parents=True, exist_ok=True)
    (out_dir / "complexes").mkdir(parents=True, exist_ok=True)

    # Strict SE(3) & E(3) self-verification before any folding
    check_proper_se3(np.eye(3))
    targets_dir = Path(args.targets_dir)
    stars = _load_target_quotient_stars(targets_dir) if targets_dir.is_dir() else []

    fastas = sorted(Path(args.fastas_dir).glob("*.fa")) if Path(args.fastas_dir).is_dir() else []
    phase = str(getattr(args, "phase", "all") or "all")
    monomer_results: list[dict[str, Any]] = []
    complex_results: list[dict[str, Any]] = []

    if not args.dry_run and fastas:
        import torch

        if phase in ("all", "monomers"):
            esm_bundle = None
            nb_bundle = None
            for fa in fastas:
                lines = [ln.strip() for ln in fa.read_text(encoding="utf-8").splitlines() if ln.strip()]
                seq = "".join(ln for ln in lines if not ln.startswith(">"))
                stem = fa.stem
                out_pdb = out_dir / "monomers" / f"{stem}.pdb"
                is_vhh = any(v in stem for v in VHH_NAMES)
                if not is_vhh:
                    if esm_bundle is None:
                        from transformers import AutoTokenizer, EsmForProteinFolding

                        tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
                        mdl = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
                        mdl = mdl.cuda().eval() if torch.cuda.is_available() else mdl.eval()
                        esm_bundle = (tok, mdl)
                    mres = fold_monomer_esmfold(seq, out_pdb, model_bundle=esm_bundle)
                    if not out_pdb.is_file() or out_pdb.stat().st_size == 0:
                        raise RuntimeError(f"ESMFold failed to write non-empty PDB: {out_pdb}")
                    mres["chirality"] = check_pdb_ca_chirality(out_pdb)
                else:
                    if nb_bundle is None:
                        nb_bundle = load_nanobodybuilder2_bundle()
                    mres = fold_monomer_nanobodybuilder2(seq, out_pdb, nb_bundle=nb_bundle)

                scaff_pdb = Path(args.scaffolds_dir) / f"{stem.split('__')[0]}.pdb"
                if scaff_pdb.is_file() and out_pdb.is_file():
                    p_us = subprocess.run([args.usalign_bin, str(out_pdb), str(scaff_pdb)], capture_output=True, text=True, check=False)
                    if p_us.returncode == 0:
                        mres["usalign"] = parse_usalign_output(p_us.stdout)
                monomer_results.append({"design": stem, **mres})

            if esm_bundle is not None:
                try:
                    esm_bundle[1].cpu()
                except Exception:
                    pass
            esm_bundle = None
            nb_bundle = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if phase == "monomers":
                (out_dir / "monomers_partial.json").write_text(
                    json.dumps(monomer_results, indent=2) + "\n", encoding="utf-8"
                )

        cofold_modes = {m.strip() for m in str(getattr(args, "cofold_modes", "tectomor_soluble,tectomor_vanilla")).split(",") if m.strip()}
        pair_jobs = _select_cofold_pair_jobs(fastas, stars, cofold_modes)
        chai_by_pair: dict[str, dict[str, Any]] = {}
        boltz_by_pair: dict[str, dict[str, Any]] = {}

        if phase in ("all", "chai1") and pair_jobs:
            for stem, seq, star in pair_jobs:
                eff_star = _fit_star_to_gpu_budget(star, len(seq), targets_dir)
                t_chains = quotient_star_to_target_chains(eff_star)
                pname = f"{stem}__vs__{eff_star['target_id']}"
                chai_by_pair[pname] = {
                    "target_chains": [lbl for lbl, _ in t_chains],
                    "quotient_radius_a": eff_star["radius_a"],
                    "chai1": run_chai1_cofold(
                        seq, t_chains, pname, out_dir,
                        num_recycles=args.chai_recycles,
                        num_timesteps=args.chai_timesteps,
                        num_samples=getattr(args, "chai_samples", 3),
                        seed=args.seed,
                    ),
                }
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if phase == "chai1":
                (out_dir / "chai1_partial.json").write_text(
                    json.dumps(chai_by_pair, indent=2) + "\n", encoding="utf-8"
                )

        if phase in ("all", "boltz2") and pair_jobs:
            for stem, seq, star in pair_jobs:
                eff_star = _fit_star_to_gpu_budget(star, len(seq), targets_dir)
                t_chains = quotient_star_to_target_chains(eff_star)
                pname = f"{stem}__vs__{eff_star['target_id']}"
                boltz_by_pair[pname] = {
                    "target_chains": [lbl for lbl, _ in t_chains],
                    "quotient_radius_a": eff_star["radius_a"],
                    "boltz2": run_boltz2_cofold(
                        seq, t_chains, pname, out_dir,
                        diffusion_samples=args.boltz_samples, seed=args.seed,
                    ),
                }
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if phase == "boltz2":
                (out_dir / "boltz2_partial.json").write_text(
                    json.dumps(boltz_by_pair, indent=2) + "\n", encoding="utf-8"
                )

        if phase == "all":
            for stem, _seq, star in pair_jobs:
                pname = f"{stem}__vs__{star['target_id']}"
                if pname in chai_by_pair and pname in boltz_by_pair:
                    complex_results.append({
                        "pair": pname,
                        "target_chains": chai_by_pair[pname]["target_chains"],
                        "chai1": chai_by_pair[pname]["chai1"],
                        "boltz2": boltz_by_pair[pname]["boltz2"],
                    })
            if complex_results and not list((out_dir / "complexes").glob("*.pdb")):
                raise RuntimeError("Phase B co-folding produced 0 PDBs in complexes/")

    summary = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "seed": int(args.seed),
        "encoder_source": "pretrained_weights",
        "fallback_used": False,
        "cofolding_guards": {
            "se3_min_det": 0.9999,
            "e3_reflections_rejected": True,
            "quotient_star_radius_a": 14.0,
            "cleft_shell_100pct_a": 8.0,
        },
        "quotient_stars_prepared": [
            {k: v for k, v in s.items() if k != "residues"} for s in stars
        ],
        "monomer_results": monomer_results,
        "complex_results": complex_results,
    }
    if phase == "all":
        (out_dir / "fold_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tectomor remote SE(3)-guarded refolding & quotient-star co-folding worker.")
    p.add_argument("--cohort-manifest", type=Path, default=None)
    p.add_argument("--scaffolds-dir", type=Path, default=Path("data/bundle/scaffolds"))
    p.add_argument("--fastas-dir", type=Path, default=Path("data/mpnn/selected_fastas"))
    p.add_argument("--targets-dir", type=Path, default=Path("data/bundle/targets"))
    p.add_argument("--out-dir", type=Path, default=Path("data/results/fold"))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--chai-recycles", type=int, default=3)
    p.add_argument("--chai-timesteps", type=int, default=200)
    p.add_argument("--chai-samples", type=int, default=3)
    p.add_argument("--boltz-samples", type=int, default=3)
    p.add_argument("--cofold-modes", type=str, default="tectomor_soluble,tectomor_vanilla")
    p.add_argument("--phase", choices=("all", "monomers", "chai1", "boltz2"), default="all")
    p.add_argument("--usalign-bin", type=str, default="USalign")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.phase == "all" and not args.dry_run:
        # Execute monomers -> chai1 -> boltz2 in separate subprocesses for 100% OS-level CUDA memory release
        fwd_args = [
            "--scaffolds-dir", str(args.scaffolds_dir),
            "--fastas-dir", str(args.fastas_dir),
            "--targets-dir", str(args.targets_dir),
            "--out-dir", str(args.out_dir),
            "--seed", str(args.seed),
            "--chai-recycles", str(args.chai_recycles),
            "--chai-timesteps", str(args.chai_timesteps),
            "--chai-samples", str(args.chai_samples),
            "--boltz-samples", str(args.boltz_samples),
            "--cofold-modes", str(args.cofold_modes),
            "--usalign-bin", str(args.usalign_bin),
        ]
        if args.cohort_manifest is not None:
            fwd_args.extend(["--cohort-manifest", str(args.cohort_manifest)])
        for subphase in ("monomers", "chai1", "boltz2"):
            subprocess.run(
                [sys.executable, "-B", "-u", __file__, *fwd_args, "--phase", subphase],
                check=True,
            )

        out_dir = Path(args.out_dir)
        monomer_results = json.loads((out_dir / "monomers_partial.json").read_text(encoding="utf-8")) if (out_dir / "monomers_partial.json").is_file() else []
        chai_map = json.loads((out_dir / "chai1_partial.json").read_text(encoding="utf-8")) if (out_dir / "chai1_partial.json").is_file() else {}
        boltz_map = json.loads((out_dir / "boltz2_partial.json").read_text(encoding="utf-8")) if (out_dir / "boltz2_partial.json").is_file() else {}
        complex_results = [
            {
                "pair": pname,
                "target_chains": chai_map[pname]["target_chains"],
                "chai1": chai_map[pname]["chai1"],
                "boltz2": boltz_map[pname]["boltz2"],
            }
            for pname in chai_map
            if pname in boltz_map
        ]
        if complex_results and not list((out_dir / "complexes").glob("*.pdb")):
            raise RuntimeError("Phase B co-folding produced 0 PDBs in complexes/")
        targets_dir = Path(args.targets_dir)
        stars = _load_target_quotient_stars(targets_dir) if targets_dir.is_dir() else []
        res = {
            "ok": True,
            "dry_run": False,
            "seed": int(args.seed),
            "encoder_source": "pretrained_weights",
            "fallback_used": False,
            "cofolding_guards": {
                "se3_min_det": 0.9999,
                "e3_reflections_rejected": True,
                "quotient_star_radius_a": 14.0,
                "cleft_shell_100pct_a": 8.0,
            },
            "quotient_stars_prepared": [{k: v for k, v in s.items() if k != "residues"} for s in stars],
            "monomer_results": monomer_results,
            "complex_results": complex_results,
        }
        (out_dir / "fold_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    else:
        res = run_worker(args)
    print(json.dumps({"ok": res["ok"], "dry_run": res["dry_run"], "quotient_stars": len(res["quotient_stars_prepared"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
