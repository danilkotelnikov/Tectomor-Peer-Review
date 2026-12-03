#!/usr/bin/env python3
"""Unified JointScaffold representation synchronizing 3D SE(3) geometry, sequence, and masks.

Enforces folding continuity, proper SE(3) local frames (rejecting E(3) reflections),
L-amino-acid tetrahedral chirality, chemical liability freedom, disulfide topology,
paratope anti-Glycine-Trap grammar, and terminal SAP shielding in a deterministic
`.json` + `.npz` + `.pdb` container.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import scaffold_grammar as sg
import screw_manifold as sm

VALID_FAMILIES: tuple[str, ...] = (
    "vhh",
    "darpin",
    "ankyrin",
    "affibody",
    "alpha_solenoid",
    "beta_solenoid",
    "toroid",
    "minibinder_3hb",
    "custom_regular",
)

FAMILY_ALIASES: dict[str, str] = {
    "solenoid": "alpha_solenoid",
    "globular": "custom_regular",
}

ORACLE_METRIC_KEYS: tuple[str, ...] = (
    "plddt",
    "ptm",
    "iptm",
    "sc_rmsd",
    "dockq",
    "bsa_a2",
    "openmm_clashes",
    "gromacs_rmsf_a",
)

FIXED_ZIP_TIME: tuple[int, int, int, int, int, int] = (2026, 11, 30, 0, 0, 0)
PARATOPE_ALLOWED = set("RWTYHNQDEKSA")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_family(family: str) -> str:
    f = family.strip().lower()
    f = FAMILY_ALIASES.get(f, f)
    return f if f in VALID_FAMILIES else "custom_regular"


def compute_se3_frames(backbone_atoms: np.ndarray) -> dict[str, np.ndarray]:
    """Compute proper SE(3) local residue frames `(R, t)` from `[L, 5, 3]` `(N, CA, C, O, CB)`."""
    arr = np.asarray(backbone_atoms, dtype=float)
    if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1] < 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected backbone_atoms shape (L>=1, >=3, 3), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr[:, :3, :]))):
        raise ValueError("Non-finite backbone coordinates in compute_se3_frames")

    n_res = arr.shape[0]
    N_xyz = arr[:, 0, :]
    CA_xyz = arr[:, 1, :]
    C_xyz = arr[:, 2, :]

    t = CA_xyz.copy()
    R = np.zeros((n_res, 3, 3), dtype=float)
    for i in range(n_res):
        v1 = C_xyz[i] - CA_xyz[i]
        v2 = N_xyz[i] - CA_xyz[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            raise ValueError(f"Degenerate zero-length backbone bond at residue {i}")
        e1 = v1 / n1
        u2 = v2 - float(np.dot(v2, e1)) * e1
        u2_norm = float(np.linalg.norm(u2))
        if u2_norm < 1e-6:
            raise ValueError(f"Collinear (N, CA, C) backbone atoms at residue {i}")
        e2 = u2 / u2_norm
        e3 = np.cross(e1, e2)
        Ri = np.column_stack([e1, e2, e3])
        ok, orth_err, det = sm.validate_so3(Ri, max_orth_err=1e-4, min_det=0.9999)
        if not ok:
            raise ValueError(f"Improper or non-SO(3) residue frame at {i}: orth_err={orth_err}, det={det}")
        R[i] = Ri

    return {"R": R, "t": t}


def compute_ca_chirality_volumes(backbone_atoms: np.ndarray) -> np.ndarray:
    """Compute signed tetrahedral chirality volume `dot((N - CA) x (C - CA), CB - CA)` per residue."""
    arr = np.asarray(backbone_atoms, dtype=float)
    if arr.ndim != 3 or arr.shape[1] < 5 or arr.shape[2] != 3:
        raise ValueError(f"Expected backbone_atoms shape (L, 5, 3), got {arr.shape}")
    N_xyz = arr[:, 0, :]
    CA_xyz = arr[:, 1, :]
    C_xyz = arr[:, 2, :]
    CB_xyz = arr[:, 4, :]
    cross_nc = np.cross(N_xyz - CA_xyz, C_xyz - CA_xyz)
    return np.einsum("ij,ij->i", cross_nc, CB_xyz - CA_xyz)


def _infer_disulfides(sequence: str, cb_xyz: np.ndarray) -> list[tuple[int, int]]:
    cys_idx = [i for i, aa in enumerate(sequence) if aa == "C"]
    if len(cys_idx) < 2:
        return []
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for a_i, i in enumerate(cys_idx):
        if i in used:
            continue
        best_j = None
        best_d = 999.0
        for j in cys_idx[a_i + 1 :]:
            if j in used or (j - i) < 5:
                continue
            d = float(np.linalg.norm(cb_xyz[i] - cb_xyz[j]))
            if 2.8 <= d <= 5.5 and d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            used.add(i)
            used.add(best_j)
            pairs.append((i, best_j))
    return pairs


@dataclass
class JointScaffold:
    """Synchronized structure-sequence container for regular protein scaffolds."""

    scaffold_id: str
    family: str
    source_corpus_pdb: str
    screw_params: dict[str, Any]
    backbone_atoms: np.ndarray
    se3_frames: dict[str, np.ndarray]
    roles: list[str]
    sequence: str
    aa_logits: np.ndarray
    mpnn_masks: dict[str, Any]
    liabilities: dict[str, Any]
    disulfides: list[tuple[int, int]]
    oracle_metrics: dict[str, Any] = field(default_factory=dict)
    cyclic_macrocycle: bool = False
    secondary_structure: str = ""

    @classmethod
    def from_backbone_dict(
        cls,
        scaffold_id: str,
        family: str,
        source_corpus_pdb: str,
        screw_params: Mapping[str, Any],
        atoms_dict: Mapping[str, np.ndarray],
        roles: Sequence[str],
        sequence: str,
        aa_logits: np.ndarray | None = None,
        mpnn_masks: Mapping[str, Any] | None = None,
        disulfides: Sequence[tuple[int, int]] | None = None,
        cyclic_macrocycle: bool = False,
        secondary_structure: str = "",
        oracle_metrics: Mapping[str, Any] | None = None,
    ) -> "JointScaffold":
        N = np.asarray(atoms_dict["N"], dtype=float)
        CA = np.asarray(atoms_dict["CA"], dtype=float)
        C = np.asarray(atoms_dict["C"], dtype=float)
        O = np.asarray(atoms_dict["O"], dtype=float)
        n_res = len(CA)
        if "CB" in atoms_dict and atoms_dict["CB"] is not None:
            CB = np.asarray(atoms_dict["CB"], dtype=float)
        else:
            CB = np.array([sm.reconstruct_virtual_cb(N[i], CA[i], C[i]) for i in range(n_res)], dtype=float)

        backbone_atoms = np.stack([N, CA, C, O, CB], axis=1)
        if not bool(np.all(np.isfinite(backbone_atoms))):
            raise ValueError("Non-finite backbone coordinates in JointScaffold.from_backbone_dict")
        if len(roles) != n_res or len(sequence) != n_res:
            raise ValueError(
                f"Length mismatch in JointScaffold: coords={n_res}, roles={len(roles)}, seq={len(sequence)}"
            )

        se3_frames = compute_se3_frames(backbone_atoms)
        sp_dict = dict(screw_params)
        unit_len = int(sp_dict.get("unit_length", n_res))

        if aa_logits is None:
            logits_arr = sg.build_role_aa_logits(roles, unit_len=unit_len)
        else:
            logits_arr = np.asarray(aa_logits, dtype=float)
            if logits_arr.shape != (n_res, 20):
                raise ValueError(f"Expected aa_logits shape ({n_res}, 20), got {logits_arr.shape}")

        if mpnn_masks is None:
            masks_dict = sg.build_mpnn_mask_bundle(
                scaffold_id,
                "A",
                roles,
                backbone_atoms={"N": N, "CA": CA, "C": C, "O": O, "CB": CB},
                sequence=sequence,
            )
        else:
            masks_dict = dict(mpnn_masks)

        seq_liab = sg.scan_sequence_liabilities(sequence)
        sap_stats = sg.compute_spatial_aggregation_propensity({"CA": CA, "CB": CB}, sequence)
        liab_dict = {**seq_liab, **sap_stats}

        ss_pairs = [(int(i), int(j)) for i, j in disulfides] if disulfides is not None else _infer_disulfides(sequence, CB)

        oracles: dict[str, Any] = {k: None for k in ORACLE_METRIC_KEYS}
        if oracle_metrics:
            for k, v in oracle_metrics.items():
                oracles[str(k)] = v

        return cls(
            scaffold_id=str(scaffold_id),
            family=_normalize_family(family),
            source_corpus_pdb=str(source_corpus_pdb),
            screw_params=sp_dict,
            backbone_atoms=backbone_atoms,
            se3_frames=se3_frames,
            roles=list(roles),
            sequence=str(sequence),
            aa_logits=logits_arr,
            mpnn_masks=masks_dict,
            liabilities=liab_dict,
            disulfides=ss_pairs,
            oracle_metrics=oracles,
            cyclic_macrocycle=bool(cyclic_macrocycle),
            secondary_structure=str(secondary_structure),
        )

    def to_atoms_dict(self) -> dict[str, np.ndarray]:
        return {
            "N": self.backbone_atoms[:, 0, :],
            "CA": self.backbone_atoms[:, 1, :],
            "C": self.backbone_atoms[:, 2, :],
            "O": self.backbone_atoms[:, 3, :],
            "CB": self.backbone_atoms[:, 4, :],
        }

    def save(self, out_dir: Path, prefix: str | None = None) -> dict[str, Path]:
        """Serialize deterministically to `<prefix>.json`, `<prefix>.npz`, and `<prefix>.pdb`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = prefix or re.sub(r"[^A-Za-z0-9_.-]+", "_", self.scaffold_id)

        npz_path = out_dir / f"{stem}.npz"
        pdb_path = out_dir / f"{stem}.pdb"
        json_path = out_dir / f"{stem}.json"

        # Write deterministic NPZ archive with fixed ZipInfo timestamps
        arrays_to_save = {
            "backbone_atoms.npy": self.backbone_atoms,
            "R.npy": self.se3_frames["R"],
            "t.npy": self.se3_frames["t"],
            "aa_logits.npy": self.aa_logits,
        }
        npz_buf = io.BytesIO()
        with zipfile.ZipFile(npz_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for entry_name, arr in arrays_to_save.items():
                arr_buf = io.BytesIO()
                np.save(arr_buf, np.asarray(arr, dtype=np.float64), allow_pickle=False)
                zi = zipfile.ZipInfo(entry_name, date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, arr_buf.getvalue())
        npz_bytes = npz_buf.getvalue()
        npz_path.write_bytes(npz_bytes)
        npz_sha = _sha256_bytes(npz_bytes)

        # Write PDB with optional SSBOND and cyclic LINK records
        sm.write_backbone_pdb(
            pdb_path,
            self.to_atoms_dict(),
            self.sequence,
            title=f"TECTOMOR {self.scaffold_id} ({self.family})",
            chain_id="A",
            cyclic_macrocycle=self.cyclic_macrocycle,
        )
        if self.disulfides:
            pdb_lines = pdb_path.read_text(encoding="utf-8").splitlines()
            insert_idx = 2 if len(pdb_lines) >= 2 else 0
            ss_lines = []
            cb_arr = self.backbone_atoms[:, 4, :]
            for idx_ss, (i, j) in enumerate(self.disulfides, start=1):
                d_cb = float(np.linalg.norm(cb_arr[i] - cb_arr[j]))
                ss_lines.append(
                    f"SSBOND {idx_ss:3d} CYS A {i + 1:4d}    CYS A {j + 1:4d}                          1555   1555 {d_cb:5.2f}"
                )
            pdb_lines = pdb_lines[:insert_idx] + ss_lines + pdb_lines[insert_idx:]
            pdb_path.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

        pdb_sha = _sha256_bytes(pdb_path.read_bytes())

        payload = {
            "schema": 1,
            "scaffold_id": self.scaffold_id,
            "family": self.family,
            "source_corpus_pdb": self.source_corpus_pdb,
            "screw_params": self.screw_params,
            "roles": self.roles,
            "sequence": self.sequence,
            "mpnn_masks": self.mpnn_masks,
            "liabilities": self.liabilities,
            "disulfides": [[int(i), int(j)] for i, j in self.disulfides],
            "oracle_metrics": self.oracle_metrics,
            "cyclic_macrocycle": self.cyclic_macrocycle,
            "secondary_structure": self.secondary_structure,
            "npz_file": npz_path.name,
            "pdb_file": pdb_path.name,
            "npz_sha256": npz_sha,
            "pdb_sha256": pdb_sha,
        }
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {"json": json_path, "npz": npz_path, "pdb": pdb_path}

    @classmethod
    def load(cls, json_path: Path) -> "JointScaffold":
        """Load JointScaffold from `.json` + `.npz` verifying SHA-256 and SE(3) validity."""
        json_path = Path(json_path)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        npz_path = json_path.parent / meta["npz_file"]
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing companion NPZ file: {npz_path}")
        actual_sha = _sha256_bytes(npz_path.read_bytes())
        expected_sha = str(meta.get("npz_sha256") or "").strip()
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(f"NPZ SHA-256 mismatch for {npz_path.name}: {actual_sha} != {expected_sha}")

        pdb_rel = meta.get("pdb_file")
        if pdb_rel:
            pdb_path = json_path.parent / str(pdb_rel)
            if not pdb_path.exists():
                raise FileNotFoundError(f"Missing companion PDB file: {pdb_path}")
            expected_pdb_sha = str(meta.get("pdb_sha256") or "").strip()
            actual_pdb_sha = _sha256_bytes(pdb_path.read_bytes())
            if not expected_pdb_sha or actual_pdb_sha != expected_pdb_sha:
                raise ValueError(f"PDB SHA-256 mismatch for {pdb_path.name}: {actual_pdb_sha} != {expected_pdb_sha}")

        with np.load(npz_path, allow_pickle=False) as zf:
            backbone_atoms = np.array(zf["backbone_atoms"], dtype=float)
            R = np.array(zf["R"], dtype=float)
            t = np.array(zf["t"], dtype=float)
            aa_logits = np.array(zf["aa_logits"], dtype=float)

        seq_str = str(meta["sequence"])
        roles_list = list(meta["roles"])
        n_res = len(seq_str)
        if (
            backbone_atoms.shape != (n_res, 5, 3)
            or R.shape != (n_res, 3, 3)
            or t.shape != (n_res, 3)
            or aa_logits.shape != (n_res, 20)
            or len(roles_list) != n_res
        ):
            raise ValueError(
                f"Shape/length mismatch loading JointScaffold: seq={n_res}, bb={backbone_atoms.shape}, R={R.shape}, t={t.shape}, logits={aa_logits.shape}"
            )
        if not (
            bool(np.all(np.isfinite(backbone_atoms)))
            and bool(np.all(np.isfinite(R)))
            and bool(np.all(np.isfinite(t)))
            and bool(np.all(np.isfinite(aa_logits)))
        ):
            raise ValueError("Non-finite array values in loaded JointScaffold NPZ")

        for i in range(len(R)):
            ok, orth_err, det = sm.validate_so3(R[i], max_orth_err=1e-4, min_det=0.9999)
            if not ok:
                raise ValueError(f"Loaded SE(3) frame {i} is invalid/improper: orth_err={orth_err}, det={det}")

        return cls(
            scaffold_id=str(meta["scaffold_id"]),
            family=str(meta["family"]),
            source_corpus_pdb=str(meta["source_corpus_pdb"]),
            screw_params=dict(meta["screw_params"]),
            backbone_atoms=backbone_atoms,
            se3_frames={"R": R, "t": t},
            roles=roles_list,
            sequence=seq_str,
            aa_logits=aa_logits,
            mpnn_masks=dict(meta["mpnn_masks"]),
            liabilities=dict(meta["liabilities"]),
            disulfides=[(int(p[0]), int(p[1])) for p in meta.get("disulfides", [])],
            oracle_metrics=dict(meta.get("oracle_metrics", {})),
            cyclic_macrocycle=bool(meta.get("cyclic_macrocycle", False)),
            secondary_structure=str(meta.get("secondary_structure", "")),
        )


def validate_consistency(scaffold: JointScaffold) -> dict[str, Any]:
    """Enforce folding, SE(3)/chirality, chemical liability, disulfide, and SAP invariants."""
    failures: list[str] = []
    checks: dict[str, bool] = {}

    n_res = len(scaffold.sequence)
    bb = np.asarray(scaffold.backbone_atoms, dtype=float)
    if bb.shape != (n_res, 5, 3) or len(scaffold.roles) != n_res or scaffold.aa_logits.shape != (n_res, 20):
        failures.append("shape_mismatch")
        return {"ok": False, "failures": failures, "checks": {"shapes_valid": False}, "metrics": {}}
    checks["shapes_valid"] = True
    if not bool(np.all(np.isfinite(bb))):
        failures.append("nonfinite_backbone_atoms")
        checks["finite_backbone_atoms"] = False
        return {"ok": False, "failures": failures, "checks": checks, "metrics": {}}
    checks["finite_backbone_atoms"] = True

    atoms = scaffold.to_atoms_dict()

    # 1. Folding & Bond Continuity
    pep = sm.measure_peptide_bond_continuity(atoms, cyclic_macrocycle=scaffold.cyclic_macrocycle)
    clashes, min_dist = sm.count_backbone_clashes(atoms, clash_cutoff_a=2.35, cyclic_macrocycle=scaffold.cyclic_macrocycle)
    checks["zero_chain_breaks"] = pep["chain_breaks_gt_1p65a"] == 0
    checks["zero_backbone_clashes"] = clashes == 0
    if not checks["zero_chain_breaks"]:
        failures.append(f"chain_breaks={pep['chain_breaks_gt_1p65a']}")
    if not checks["zero_backbone_clashes"]:
        failures.append(f"backbone_clashes={clashes} (min_dist={min_dist} A)")

    # 2. SE(3) & L-amino acid CA Chirality (rejects E(3) mirror reflections)
    R_stored = np.asarray(scaffold.se3_frames["R"], dtype=float)
    se3_ok = R_stored.shape == (n_res, 3, 3)
    max_orth = 0.0
    min_det = 1.0
    if se3_ok:
        for i in range(n_res):
            ok_i, oe, dt = sm.validate_so3(R_stored[i], max_orth_err=1e-4, min_det=0.9999)
            max_orth = max(max_orth, oe) if np.isfinite(oe) else 999.0
            min_det = min(min_det, dt) if np.isfinite(dt) else -999.0
            if not ok_i:
                se3_ok = False
                break
    if se3_ok:
        try:
            recomp = compute_se3_frames(bb)
            if float(np.max(np.abs(recomp["R"] - R_stored))) > 1e-3:
                se3_ok = False
        except ValueError:
            se3_ok = False
    checks["proper_se3_frames"] = bool(se3_ok)
    if not se3_ok:
        failures.append(f"improper_or_invalid_se3_frames (max_orth={max_orth:.2e}, min_det={min_det:.6f})")

    chi_vols = compute_ca_chirality_volumes(bb)
    min_chi = float(np.min(chi_vols)) if len(chi_vols) else 0.0
    checks["l_aa_chirality"] = bool(np.all(np.isfinite(chi_vols)) and min_chi > 0.5)
    if not checks["l_aa_chirality"]:
        failures.append(f"e3_chirality_violation (min_ca_vol={min_chi:.4f} <= 0.5)")

    # 3. Chemical Liabilities & Disulfide Topology
    liab = sg.scan_sequence_liabilities(scaffold.sequence)
    checks["zero_nglyc"] = liab["nglyc"] == 0
    checks["zero_deamidation"] = liab["deamidation"] == 0
    checks["zero_isomerization"] = liab["isomerization"] == 0
    checks["even_cys_count"] = liab["unpaired_cys"] == 0
    if not checks["zero_nglyc"]:
        failures.append(f"nglyc_motifs={liab['nglyc']}")
    if not checks["zero_deamidation"]:
        failures.append(f"deamidation_motifs={liab['deamidation']}")
    if not checks["zero_isomerization"]:
        failures.append(f"isomerization_motifs={liab['isomerization']}")
    if not checks["even_cys_count"]:
        failures.append(f"unpaired_cys={liab['unpaired_cys']}")

    cys_indices = {i for i, aa in enumerate(scaffold.sequence) if aa == "C"}
    cb_arr = atoms["CB"]
    ss_ok = True
    covered_cys: set[int] = set()
    if cys_indices:
        for i, j in scaffold.disulfides:
            if i in covered_cys or j in covered_cys or i >= j:
                ss_ok = False
                break
            if i not in cys_indices or j not in cys_indices:
                ss_ok = False
                break
            d_cb = float(np.linalg.norm(cb_arr[i] - cb_arr[j]))
            if abs(i - j) < 4 or not (2.8 <= d_cb <= 5.5):
                ss_ok = False
                break
            covered_cys.add(i)
            covered_cys.add(j)
        if covered_cys != cys_indices:
            ss_ok = False
    elif scaffold.disulfides:
        ss_ok = False
    checks["valid_disulfide_topology"] = ss_ok
    if not ss_ok:
        failures.append("invalid_disulfide_topology")

    # 4. Biological / Developability Grammar & Terminal SAP
    paratope_idx = [i for i, r in enumerate(scaffold.roles) if r == "paratope"]
    if paratope_idx:
        p_aas = [scaffold.sequence[i] for i in paratope_idx]
        p_gly_rate = p_aas.count("G") / len(p_aas)
        p_bad = [scaffold.sequence[i] for i in paratope_idx if scaffold.sequence[i] not in PARATOPE_ALLOWED]
    else:
        p_gly_rate = 0.0
        p_bad = []
    checks["zero_paratope_glycine"] = p_gly_rate == 0.0
    checks["paratope_alphabet_valid"] = len(p_bad) == 0
    if not checks["zero_paratope_glycine"]:
        failures.append(f"paratope_glycine_rate={p_gly_rate:.4f}")
    if not checks["paratope_alphabet_valid"]:
        failures.append(f"disallowed_paratope_aa={''.join(sorted(set(p_bad)))}")

    sap = sg.compute_spatial_aggregation_propensity(atoms, scaffold.sequence)
    n_repeats = int(scaffold.screw_params.get("n_repeats", 1))
    open_ended = (not scaffold.cyclic_macrocycle) and (n_repeats >= 2 or "cap" in scaffold.roles)
    if open_ended:
        checks["polar_terminal_sap"] = sap["terminal_sap"] < 0.0
        if not checks["polar_terminal_sap"]:
            failures.append(f"open_end_terminal_sap={sap['terminal_sap']:.4f} >= 0.0")
    else:
        checks["polar_terminal_sap"] = True

    metrics = {
        "length": n_res,
        "chain_breaks": pep["chain_breaks_gt_1p65a"],
        "backbone_clashes": clashes,
        "min_nonbonded_dist_a": min_dist,
        "max_se3_orth_err": round(max_orth, 8),
        "min_se3_det": round(min_det, 8),
        "min_ca_chirality_vol": round(min_chi, 4),
        "paratope_glycine_rate": round(p_gly_rate, 4),
        "terminal_sap": sap["terminal_sap"],
        "total_liabilities": liab["total_liabilities"],
    }
    return {"ok": len(failures) == 0, "failures": failures, "checks": checks, "metrics": metrics}


def run_selftest() -> int:
    import tempfile

    inv = sm.steer_and_invent_scaffold(
        "TM-AlphaSol-L28",
        4,
        {"theta_deg": (-35.0, -18.0), "tau_a": (8.5, 12.2)},
        seed=11,
        n_particles=12,
        n_steps=4,
    )
    s = inv["summary"]
    roles = sg.assign_3d_structural_roles(
        inv["atoms"], s["unit_length"], s["n_repeats"], s["secondary_structure_unit"], scaffold_family="solenoid"
    )
    seq_res = sg.sample_sequences_for_roles(roles, s["unit_length"], mode="hard_grammar", n_samples=8, seed=11)
    rep_seq = sg.repair_sequence_confluent(seq_res["champion_sequence"], roles)["repaired_seq"]
    js = JointScaffold.from_backbone_dict(
        scaffold_id="TM-AlphaSol-L28-selftest",
        family="alpha_solenoid",
        source_corpus_pdb="synthetic_floquet",
        screw_params=s,
        atoms_dict=inv["atoms"],
        roles=roles,
        sequence=rep_seq,
        secondary_structure=s["secondary_structure_unit"] * s["n_repeats"],
    )
    vc = validate_consistency(js)
    assert vc["ok"], f"Consistency check failed on clean scaffold: {vc}"

    with tempfile.TemporaryDirectory() as tmp:
        saved = js.save(Path(tmp))
        js2 = JointScaffold.load(saved["json"])
        assert js2.sequence == js.sequence and np.allclose(js2.backbone_atoms, js.backbone_atoms)

    print(json.dumps({"module": "joint_scaffold", "ok": True, "min_chi_vol": vc["metrics"]["min_ca_chirality_vol"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
