#!/usr/bin/env python3
"""Universal biophysical role grammar and anti-Glycine-Trap sequence sampler.

Assigns structural residue roles (`core`, `rim`, `paratope`, `cap`, `hallmark`,
`disulfide`) directly from 3D coordinates (`CA`, `CB`) across nanobodies (VHH),
ankyrin repeats (DARPins), affibodies (three-helix Z-bundles), and newly invented
Tectomor screw-manifold scaffolds. Eliminates the unconstrained Glycine Trap,
Serine Shift, uncapped terminal hydrophobicity, and chemical liabilities
(`N-X-S/T`, `NG/NS`, `DG/DS`, unpaired `Cys`) prior to sequence decoding.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA20)}

# Kyte & Doolittle (1982) hydropathy index
KD_HYDROPATHY = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}

# Steric volume proxy (normalized 0..1; Gly=0.0, Trp=1.0) explaining unconstrained Glycine Trap
STERIC_FOOTPRINT = {
    "G": 0.00, "A": 0.14, "S": 0.18, "C": 0.24, "P": 0.28,
    "D": 0.30, "T": 0.31, "N": 0.33, "V": 0.38, "E": 0.42,
    "Q": 0.44, "H": 0.48, "L": 0.52, "I": 0.52, "M": 0.53,
    "K": 0.58, "R": 0.68, "F": 0.72, "Y": 0.76, "W": 1.00,
}

ROLE_POOLS: dict[str, str] = {
    "core": "AVLIMFYW",
    "paratope": "RWTYHNQDEKSA",  # 12 Greek-grammar recognition residues (excludes G, P, C, F, I, M, L, V)
    "rim": "ADEHKNQRSTY",
    "cap": "ADEHKNPQRST",        # Polar hydrophilic terminal cap shielding hydrophobic repeat faces
    "turn": "GNPSTDAK",
    "hallmark": "FERGYQRL",
    "vhh_fr2_kinked": "FERG",
    "vhh_fr2_extended": "YQRL",
    "disulfide": "C",
}


def calibrate_empirical_vhh_priors(vhh_crystals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure disulfide CB-CB geometry and FR2/CDR3 kinked vs extended regimes on crystal VHHs."""
    cb_dists: list[float] = []
    inter_loop_ss_count = 0
    kinked_count = 0

    for entry in vhh_crystals:
        res_list = entry["binder_residues"]
        cys_res = [r for r in res_list if r["resname"] == "CYS" and r.get("cb") is not None]
        has_extra_ss = False
        for i in range(len(cys_res)):
            for j in range(i + 1, len(cys_res)):
                if abs(i - j) < 1 and abs(int(re.sub(r"\D", "", cys_res[i]["resi_auth"]) or "0") - int(re.sub(r"\D", "", cys_res[j]["resi_auth"]) or "0")) < 5:
                    continue
                ci = np.asarray(cys_res[i]["cb"], dtype=float)
                cj = np.asarray(cys_res[j]["cb"], dtype=float)
                d = float(np.linalg.norm(ci - cj))
                if d < 5.0:
                    cb_dists.append(d)
                    if len(cys_res) >= 4:
                        has_extra_ss = True
        if has_extra_ss:
            inter_loop_ss_count += 1
        # Heuristic kinked check: C-terminal CDR3 stem contacts FR2 positions ~37..47 (< 6.5 A CA-CA)
        if len(res_list) >= 110:
            fr2_ca = np.array([r["ca"] for r in res_list[34:48]], dtype=float)
            cdr3_ca = np.array([r["ca"] for r in res_list[96 : min(len(res_list) - 8, 118)]], dtype=float)
            if len(fr2_ca) > 0 and len(cdr3_ca) > 0:
                min_contact = float(np.min(np.sqrt(np.sum((fr2_ca[:, None, :] - cdr3_ca[None, :, :]) ** 2, axis=-1))))
                if min_contact <= 6.8:
                    kinked_count += 1

    if not cb_dists:
        cb_min, cb_max, cb_mean = 3.55, 4.35, 3.85
    else:
        cb_min = float(np.min(cb_dists)) - 0.15
        cb_max = float(np.max(cb_dists)) + 0.15
        cb_mean = float(np.mean(cb_dists))

    n_tot = max(len(vhh_crystals), 1)
    return {
        "n_vhh_crystals": len(vhh_crystals),
        "n_disulfide_bridges_measured": len(cb_dists),
        "cb_cb_mean_a": round(cb_mean, 4),
        "cb_cb_window_a": [round(cb_min, 3), round(cb_max, 3)],
        "inter_loop_disulfide_rate": round(inter_loop_ss_count / n_tot, 4),
        "kinked_cdr3_fraction": round(kinked_count / n_tot, 4),
    }


def assign_3d_structural_roles(
    atoms: Mapping[str, np.ndarray],
    unit_len: int,
    n_repeats: int,
    ss_unit: str,
    scaffold_family: str = "solenoid",
    cb_ss_window: tuple[float, float] = (3.45, 4.45),
    allow_disulfides: bool = False,
) -> list[str]:
    """Assign residue roles (`core`, `paratope`, `rim`, `cap`, `turn`, `disulfide`) from 3D geometry."""
    ca = np.asarray(atoms["CA"], dtype=float)
    cb = np.asarray(atoms["CB"], dtype=float)
    n_res = len(ca)
    center = ca.mean(axis=0)

    diff = ca[:, None, :] - ca[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    neighbors_10a = np.sum(dmat < 10.0, axis=1)
    core_cut = float(np.quantile(neighbors_10a, 0.62))

    ss_full = (ss_unit * n_repeats)[:n_res]
    roles: list[str] = []
    for i in range(n_res):
        rep_idx = i // max(unit_len, 1)
        ss_ch = ss_full[i] if i < len(ss_full) else "H"
        radial = ca[i] - center
        radial_xy = np.array([radial[0], radial[1], 0.0], dtype=float)
        r_norm = float(np.linalg.norm(radial_xy))
        cb_vec = cb[i] - ca[i]
        cb_norm = float(np.linalg.norm(cb_vec))
        outward_dot = float(np.dot(cb_vec / max(cb_norm, 1e-8), radial_xy / max(r_norm, 1e-8)))

        if ss_ch in ("T", "L"):
            roles.append("turn")
        elif scaffold_family in ("solenoid", "darpin") and n_repeats >= 2 and rep_idx in (0, n_repeats - 1) and neighbors_10a[i] < core_cut:
            roles.append("cap")
        elif outward_dot > 0.22 and neighbors_10a[i] <= core_cut and (i % max(unit_len, 1)) in range(1, max(unit_len - 2, 3)):
            roles.append("paratope")
        elif neighbors_10a[i] >= core_cut or outward_dot < -0.20:
            roles.append("core")
        else:
            roles.append("rim")

    if allow_disulfides:
        cb_diff = cb[:, None, :] - cb[None, :, :]
        cb_d = np.sqrt(np.sum(cb_diff * cb_diff, axis=-1))
        lo, hi = cb_ss_window
        used_units: set[int] = set()
        for i in range(n_res):
            u_i = i // max(unit_len, 1)
            if u_i in used_units or roles[i] in ("turn", "paratope"):
                continue
            for j in range(i + 12, min(i + unit_len, n_res)):
                if (j // max(unit_len, 1)) != u_i or roles[j] in ("turn", "paratope"):
                    continue
                if lo <= cb_d[i, j] <= hi:
                    roles[i] = "disulfide"
                    roles[j] = "disulfide"
                    used_units.add(u_i)
                    break
    return roles


def scan_sequence_liabilities(seq: str) -> dict[str, Any]:
    s = seq.upper()
    nglyc = len(re.findall(r"(?=(N[^P\s][ST]))", s))
    deam = len(re.findall(r"N[GS]", s))
    isom = len(re.findall(r"D[GS]", s))
    cys_n = s.count("C")
    unpaired_cys = cys_n % 2
    gravy = float(np.mean([KD_HYDROPATHY.get(a, 0.0) for a in s])) if s else 0.0
    return {
        "nglyc": nglyc,
        "deamidation": deam,
        "isomerization": isom,
        "cys_count": cys_n,
        "unpaired_cys": unpaired_cys,
        "total_liabilities": nglyc + deam + isom + unpaired_cys,
        "gravy": round(gravy, 4),
    }


def sample_sequences_for_roles(
    roles: Sequence[str],
    unit_len: int,
    mode: str,
    n_samples: int = 24,
    temperature: float = 0.20,
    seed: int = 11,
) -> dict[str, Any]:
    """Legacy toy_baseline steric-footprint Boltzmann sampler (NOT ProteinMPNN).

    Models the exact steric sequence-to-backbone objective where unconstrained low-T
    decoding falls into the Glycine Trap and Serine Shift at surface/paratope sites,
    and evaluates soft logit penalties vs hard confluent role + motif exclusion.
    Use remote ProteinMPNN/SolubleMPNN on IBM GPUs for inverse-folded sequence design.
    """
    if mode not in ("unconstrained", "soft_grammar", "hard_grammar"):
        raise ValueError(f"Invalid grammar mode: {mode}")
    rng = np.random.default_rng(seed)
    n_res = len(roles)
    seqs: list[str] = []

    for _ in range(n_samples):
        chars: list[str] = []
        # Optional quasi-repeat anchor bias so internal repeats share ~65% identity (gene-synthesis safe)
        repeat_proto = rng.normal(0.0, 0.35, size=(max(unit_len, 1), len(AA20)))

        for pos, role in enumerate(roles):
            logits = np.zeros(len(AA20), dtype=float) + repeat_proto[pos % max(unit_len, 1)]
            for idx, aa in enumerate(AA20):
                vol = STERIC_FOOTPRINT[aa]
                hyd = KD_HYDROPATHY[aa]
                if role == "core":
                    # Buried positions favor hydrophobic packing; unconstrained still leaks small A/G
                    logits[idx] += 0.45 * hyd - 0.6 * abs(vol - 0.48)
                elif role == "paratope":
                    # Fixed-backbone local steric loss favors minimal side chains (G/S/A) when unconstrained!
                    logits[idx] += -1.35 * vol - 0.12 * abs(hyd + 0.6)
                elif role == "cap":
                    logits[idx] += -0.40 * hyd - 0.5 * vol
                elif role == "turn":
                    logits[idx] += (0.85 if aa in "GNPSTDA" else -0.6)
                else:
                    logits[idx] += -0.35 * hyd - 0.4 * vol

            post_temp_bias = np.zeros(len(AA20), dtype=float)
            if mode == "soft_grammar":
                # Post-temperature log-probability soft bias (matching ProteinMPNN --bias_AA_jsonl nats scale):
                # suppresses Glycine & liabilities substantially, yet remains non-zero unlike hard masking
                allowed = set(ROLE_POOLS.get(role, AA20))
                for idx, aa in enumerate(AA20):
                    if aa not in allowed:
                        post_temp_bias[idx] -= 2.10
                    if role == "paratope" and aa == "G":
                        post_temp_bias[idx] -= 2.20
                    if role != "disulfide" and aa == "C":
                        post_temp_bias[idx] -= 3.20
                if pos >= 1 and chars[pos - 1] in ("N", "D"):
                    for bad_aa in ("G", "S"):
                        post_temp_bias[AA_INDEX[bad_aa]] -= 1.90
                if pos >= 2 and chars[pos - 2] == "N" and chars[pos - 1] != "P":
                    for bad_aa in ("S", "T"):
                        post_temp_bias[AA_INDEX[bad_aa]] -= 1.90

            elif mode == "hard_grammar":
                allowed = set(ROLE_POOLS.get(role, AA20))
                # Confluent left-to-right liability exclusion before sampling -> 0 post-hoc edits guaranteed!
                if pos >= 1 and chars[pos - 1] in ("N", "D"):
                    allowed = allowed - {"G", "S"}
                if pos >= 2 and chars[pos - 2] == "N" and chars[pos - 1] != "P":
                    allowed = allowed - {"S", "T"}
                if not allowed:
                    allowed = {"A", "Q", "E", "K"}
                for idx, aa in enumerate(AA20):
                    if aa not in allowed:
                        logits[idx] = -1e9
                    elif role == "paratope":
                        # Counteract steric footprint bias inside allowed Greek recognition pool
                        logits[idx] += 1.35 * STERIC_FOOTPRINT[aa]

            scaled = (logits / max(temperature, 1e-4)) + post_temp_bias
            scaled = scaled - float(np.max(scaled))
            probs = np.exp(scaled)
            probs = probs / float(np.sum(probs))
            picked = AA20[int(rng.choice(len(AA20), p=probs))]
            chars.append(picked)

        seqs.append("".join(chars))

    # Aggregate biophysical, Glycine-Trap, diversity, and liability statistics
    paratope_idx = [i for i, r in enumerate(roles) if r == "paratope"]
    core_idx = [i for i, r in enumerate(roles) if r == "core"]
    cap_idx = [i for i, r in enumerate(roles) if r in ("cap", "rim")]

    gly_rates: list[float] = []
    ser_rates: list[float] = []
    liab_counts: list[int] = []
    core_gravys: list[float] = []
    surf_gravys: list[float] = []

    for s in seqs:
        if paratope_idx:
            p_sub = [s[i] for i in paratope_idx]
            gly_rates.append(p_sub.count("G") / len(p_sub))
            ser_rates.append(p_sub.count("S") / len(p_sub))
        else:
            gly_rates.append(0.0)
            ser_rates.append(0.0)
        scan = scan_sequence_liabilities(s)
        liab_counts.append(scan["total_liabilities"])
        if core_idx:
            core_gravys.append(float(np.mean([KD_HYDROPATHY[s[i]] for i in core_idx])))
        if cap_idx:
            surf_gravys.append(float(np.mean([KD_HYDROPATHY[s[i]] for i in cap_idx])))

    # Per-position Shannon entropy across paratope sites (in bits, max = log2(12) = 3.585)
    entropies: list[float] = []
    for i in paratope_idx:
        col = [s[i] for s in seqs]
        counts = np.array([col.count(a) for a in AA20], dtype=float)
        p = counts[counts > 0] / len(seqs)
        entropies.append(float(-np.sum(p * np.log2(p))))

    mean_core_g = float(np.mean(core_gravys)) if core_gravys else 0.0
    mean_surf_g = float(np.mean(surf_gravys)) if surf_gravys else 0.0

    return {
        "mode": mode,
        "sampler_engine": "toy_baseline",
        "is_proteinmpnn": False,
        "seed": seed,
        "n_samples": n_samples,
        "paratope_positions": len(paratope_idx),
        "paratope_glycine_rate": round(float(np.mean(gly_rates)), 4),
        "paratope_serine_rate": round(float(np.mean(ser_rates)), 4),
        "mean_liabilities_per_seq": round(float(np.mean(liab_counts)), 4),
        "zero_posthoc_edit_rate": round(float(np.mean([c == 0 for c in liab_counts])), 4),
        "core_gravy_mean": round(mean_core_g, 3),
        "surface_cap_gravy_mean": round(mean_surf_g, 3),
        "hydropathy_dipole_delta": round(mean_core_g - mean_surf_g, 3),
        "paratope_shannon_bits": round(float(np.mean(entropies)) if entropies else 0.0, 3),
        "champion_sequence": seqs[0],
    }


def build_role_aa_logits(
    roles: Sequence[str],
    unit_len: int,
    mode: str = "hard_grammar",
    temperature: float = 0.20,
    seed: int = 11,
) -> np.ndarray:
    """Construct `[L, 20]` role-conditioned amino-acid preference logits aligned to `AA20`."""
    if mode not in ("unconstrained", "soft_grammar", "hard_grammar"):
        raise ValueError(f"Invalid grammar mode: {mode}")
    rng = np.random.default_rng(seed)
    n_res = len(roles)
    u_len = max(int(unit_len), 1)
    repeat_proto = rng.normal(0.0, 0.25, size=(u_len, len(AA20)))
    logits_mat = np.zeros((n_res, len(AA20)), dtype=float)
    temp = max(float(temperature), 1e-4)

    for pos, role in enumerate(roles):
        logits = np.zeros(len(AA20), dtype=float) + repeat_proto[pos % u_len]
        for idx, aa in enumerate(AA20):
            vol = STERIC_FOOTPRINT[aa]
            hyd = KD_HYDROPATHY[aa]
            if role == "core":
                logits[idx] += 0.45 * hyd - 0.6 * abs(vol - 0.48)
            elif role == "paratope":
                logits[idx] += -1.35 * vol - 0.12 * abs(hyd + 0.6)
            elif role == "cap":
                logits[idx] += -0.40 * hyd - 0.5 * vol
            elif role == "turn":
                logits[idx] += (0.85 if aa in "GNPSTDA" else -0.6)
            elif role == "hallmark":
                logits[idx] += (1.10 if aa in ROLE_POOLS["hallmark"] else -0.8)
            else:
                logits[idx] += -0.35 * hyd - 0.4 * vol

        if mode == "soft_grammar":
            allowed = set(ROLE_POOLS.get(role, AA20))
            for idx, aa in enumerate(AA20):
                if aa not in allowed:
                    logits[idx] -= 2.10 * temp
                if role == "paratope" and aa == "G":
                    logits[idx] -= 2.20 * temp
                if role != "disulfide" and aa == "C":
                    logits[idx] -= 3.20 * temp
        elif mode == "hard_grammar":
            allowed = set(ROLE_POOLS.get(role, AA20))
            for idx, aa in enumerate(AA20):
                if aa not in allowed:
                    logits[idx] = -50.0
                elif role == "paratope":
                    logits[idx] += 1.35 * STERIC_FOOTPRINT[aa]

        logits_mat[pos] = logits / temp
    return logits_mat


def _repair_step_once(seq: str, roles: Sequence[str]) -> tuple[str, list[str]]:
    chars = list(seq.upper())
    edits: list[str] = []
    n = len(chars)
    disulfide_idx = [i for i, r in enumerate(roles) if r == "disulfide" and i < n and chars[i] == "C"]
    # Keep even pairs of disulfide-role cysteines locked; unlock trailing odd index if any
    if len(disulfide_idx) % 2 == 1:
        disulfide_idx = disulfide_idx[:-1]
    locked = set(disulfide_idx)

    # 1. Remove unpaired/extra Cys outside locked disulfide positions
    for i, aa in enumerate(chars):
        if aa == "C" and i not in locked:
            chars[i] = "S"
            edits.append(f"{i + 1}:C->S")

    # 2. Enforce anti-Glycine-Trap & allowed alphabet on paratope positions
    paratope_allowed = set(ROLE_POOLS["paratope"])
    for i, role in enumerate(roles):
        if i < n and role == "paratope" and chars[i] not in paratope_allowed:
            old_aa = chars[i]
            repl = "A" if old_aa == "P" else ("S" if old_aa in ("G", "C") else "Y")
            chars[i] = repl
            edits.append(f"{i + 1}:{old_aa}->{repl}(paratope)")

    # 3. Eliminate N-X-[ST] (X != P) via N->Q
    for m in re.finditer(r"N[^P][ST]", "".join(chars)):
        pos = m.start()
        if pos not in locked and chars[pos] == "N":
            chars[pos] = "Q"
            edits.append(f"{pos + 1}:N->Q(nglyc)")
        elif pos + 2 < n and (pos + 2) not in locked and chars[pos + 2] in ("S", "T"):
            old_aa = chars[pos + 2]
            chars[pos + 2] = "Q"
            edits.append(f"{pos + 3}:{old_aa}->Q(nglyc)")

    # 4. Eliminate NG/NS deamidation via N->Q
    for m in re.finditer(r"N[GS]", "".join(chars)):
        pos = m.start()
        if pos not in locked and chars[pos] == "N":
            chars[pos] = "Q"
            edits.append(f"{pos + 1}:N->Q(deam)")

    # 5. Eliminate DG/DS isomerization via D->E
    for m in re.finditer(r"D[GS]", "".join(chars)):
        pos = m.start()
        if pos not in locked and chars[pos] == "D":
            chars[pos] = "E"
            edits.append(f"{pos + 1}:D->E(isom)")

    return "".join(chars), edits


def repair_sequence_confluent(seq: str, roles: Sequence[str], max_iter: int = 8) -> dict[str, Any]:
    """Apply confluent idempotent liability and paratope repairs preserving paired disulfides."""
    if len(seq) != len(roles):
        raise ValueError(f"Sequence length {len(seq)} != roles length {len(roles)}")
    cur = seq.upper()
    all_edits: list[str] = []
    converged = False
    iters = 0
    for it in range(1, max(1, int(max_iter)) + 1):
        iters = it
        nxt, edits = _repair_step_once(cur, roles)
        all_edits.extend(edits)
        if nxt == cur:
            converged = True
            break
        cur = nxt

    if not converged:
        raise RuntimeError(f"Confluent sequence repair failed to converge within {max_iter} iterations")

    idem_seq, _ = _repair_step_once(cur, roles)
    if idem_seq != cur:
        raise AssertionError("Confluent repair idempotence check failed")

    return {
        "original_seq": seq,
        "repaired_seq": cur,
        "converged": converged,
        "iterations": iters,
        "edits": all_edits,
        "liabilities": scan_sequence_liabilities(cur),
    }


def compute_spatial_aggregation_propensity(atoms: Mapping[str, np.ndarray], seq: str, radius_a: float = 10.0) -> dict[str, float]:
    """Compute surface-exposed Spatial Aggregation Propensity (SAP) proxy on 3D CA coordinates."""
    ca = np.asarray(atoms["CA"], dtype=float)
    n_res = len(ca)
    if n_res == 0 or len(seq) != n_res:
        return {"mean_sap": 0.0, "max_patch_sap": 0.0, "terminal_sap": 0.0}
    diff = ca[:, None, :] - ca[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    neighbors = np.sum(dmat < 10.0, axis=1).astype(float)
    max_nb = max(float(np.max(neighbors)), 1.0)
    # Relative solvent exposure proxy s_i in [0, 1]
    sasa_frac = np.clip(1.0 - (neighbors / (max_nb + 2.0)), 0.05, 1.0)
    # Normalized Black-Mould / KD hydrophobicity shifted so Gly = 0
    hyd_norm = np.array([(KD_HYDROPATHY.get(aa, 0.0) + 0.4) / 4.9 for aa in seq], dtype=float)
    eff_hyd = sasa_frac * hyd_norm
    sap_per_res = np.zeros(n_res, dtype=float)
    for i in range(n_res):
        near = dmat[i] <= radius_a
        near[i] = True
        sap_per_res[i] = float(np.sum(eff_hyd[near]))
    term_mask = np.zeros(n_res, dtype=bool)
    cap_k = min(20, max(4, n_res // 6))
    term_mask[:cap_k] = True
    term_mask[-cap_k:] = True
    return {
        "mean_sap": round(float(np.mean(sap_per_res)), 4),
        "max_patch_sap": round(float(np.max(sap_per_res)), 4),
        "terminal_sap": round(float(np.mean(sap_per_res[term_mask])), 4),
    }


def build_mpnn_mask_bundle(
    pdb_name: str,
    chain_id: str,
    roles: Sequence[str],
    fixed_roles: Sequence[str] = ("disulfide",),
    backbone_atoms: Mapping[str, np.ndarray] | None = None,
    sequence: str | None = None,
) -> dict[str, Any]:
    """Build in-memory ProteinMPNN `fixed_positions`, `omit_AA`, `roles`, and `parsed_chains` dicts."""
    fixed_1based = [i + 1 for i, r in enumerate(roles) if r in fixed_roles]
    fixed_obj = {pdb_name: {chain_id: fixed_1based}}

    by_omit: dict[str, list[int]] = {}
    for i, role in enumerate(roles):
        allowed = set(ROLE_POOLS.get(role, AA20))
        omitted = "".join(sorted(set(AA20) - allowed))
        if omitted:
            by_omit.setdefault(omitted, []).append(i + 1)
    omit_entries = [[positions, omit_str] for omit_str, positions in sorted(by_omit.items())]
    omit_obj = {pdb_name: {chain_id: omit_entries}}
    role_counts = {r: int(roles.count(r)) for r in sorted(set(roles))}

    bundle: dict[str, Any] = {
        "pdb_name": pdb_name,
        "chain_id": chain_id,
        "length": len(roles),
        "role_counts": role_counts,
        "roles": list(roles),
        "fixed_positions": fixed_obj,
        "omit_AA": omit_obj,
    }
    if backbone_atoms is not None and all(k in backbone_atoms for k in ("N", "CA", "C", "O")):
        seq_str = sequence if (sequence and len(sequence) == len(roles)) else ("A" * len(roles))
        coords_dict = {
            f"{an}_chain_{chain_id}": [[round(float(v), 3) for v in row] for row in np.asarray(backbone_atoms[an], dtype=float)]
            for an in ("N", "CA", "C", "O")
        }
        bundle["parsed_chains"] = {
            "name": pdb_name,
            "num_of_chains": 1,
            "seq": seq_str,
            f"seq_chain_{chain_id}": seq_str,
            f"coords_chain_{chain_id}": coords_dict,
        }
    return bundle


def export_proteinmpnn_masks(
    pdb_name: str,
    chain_id: str,
    roles: Sequence[str],
    out_dir: Path,
    fixed_roles: Sequence[str] = ("disulfide",),
    backbone_atoms: Mapping[str, np.ndarray] | None = None,
    sequence: str | None = None,
) -> dict[str, Any]:
    """Export ready-to-execute ProteinMPNN `fixed_positions.jsonl`, `omit_AA.jsonl`, and optional `parsed_chains.jsonl`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_mpnn_mask_bundle(
        pdb_name,
        chain_id,
        roles,
        fixed_roles=fixed_roles,
        backbone_atoms=backbone_atoms,
        sequence=sequence,
    )

    fixed_path = out_dir / f"{pdb_name}_fixed_positions.jsonl"
    omit_path = out_dir / f"{pdb_name}_omit_AA.jsonl"
    role_path = out_dir / f"{pdb_name}_roles.json"

    fixed_path.write_text(json.dumps(bundle["fixed_positions"], sort_keys=True) + "\n", encoding="utf-8")
    omit_path.write_text(json.dumps(bundle["omit_AA"], sort_keys=True) + "\n", encoding="utf-8")
    role_path.write_text(
        json.dumps(
            {
                "pdb_name": pdb_name,
                "chain_id": chain_id,
                "length": bundle["length"],
                "role_counts": bundle["role_counts"],
                "roles": bundle["roles"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    meta: dict[str, Any] = {
        "pdb_name": pdb_name,
        "chain_id": chain_id,
        "length": bundle["length"],
        "role_counts": bundle["role_counts"],
        "fixed_positions_jsonl": fixed_path.as_posix(),
        "omit_AA_jsonl": omit_path.as_posix(),
        "roles_json": role_path.as_posix(),
    }
    if "parsed_chains" in bundle:
        parsed_path = out_dir / f"{pdb_name}_parsed_chains.jsonl"
        parsed_path.write_text(json.dumps(bundle["parsed_chains"], sort_keys=True) + "\n", encoding="utf-8")
        meta["parsed_chains_jsonl"] = parsed_path.as_posix()
    return meta


def run_selftest() -> int:
    import tempfile
    from screw_manifold import assemble_screw_repeats, build_nerf_polypeptide, motif_torsions

    phi, psi, ss = motif_torsions("DARPin-Ankyrin-33")
    u_atoms = build_nerf_polypeptide(phi, psi)
    atoms = assemble_screw_repeats(u_atoms, 4, theta_deg=11.5, tau_a=9.8, radius_a=11.0)
    roles = assign_3d_structural_roles(atoms, len(phi), 4, ss, scaffold_family="darpin")

    uncon = sample_sequences_for_roles(roles, len(phi), mode="unconstrained", seed=11)
    soft = sample_sequences_for_roles(roles, len(phi), mode="soft_grammar", seed=11)
    hard = sample_sequences_for_roles(roles, len(phi), mode="hard_grammar", seed=11)
    sap_hard = compute_spatial_aggregation_propensity(atoms, hard["champion_sequence"])

    assert uncon["paratope_glycine_rate"] > 0.25, f"Expected Glycine Trap in unconstrained mode: {uncon}"
    assert 0.0 < soft["paratope_glycine_rate"] < uncon["paratope_glycine_rate"] * 0.35, f"Unexpected soft_grammar Gly rate: {soft}"
    assert hard["paratope_glycine_rate"] == 0.0, f"Hard grammar leaked paratope Gly: {hard}"
    assert hard["zero_posthoc_edit_rate"] == 1.0, f"Hard grammar required post-hoc edits: {hard}"
    assert hard["hydropathy_dipole_delta"] > 2.0, f"Weak core-surface dipole: {hard}"

    # Verify single-bundle (n_repeats=1) never misassigns solenoid caps
    af_phi, af_psi, af_ss = motif_torsions("Affibody-3HB-58")
    af_atoms = build_nerf_polypeptide(af_phi, af_psi)
    af_roles = assign_3d_structural_roles(af_atoms, len(af_phi), 1, af_ss, scaffold_family="solenoid")
    assert "cap" not in af_roles and af_roles.count("paratope") >= 10, f"Single-bundle cap bug: {af_roles}"

    with tempfile.TemporaryDirectory() as tmp:
        mpnn_out = export_proteinmpnn_masks("DARPin_test", "A", roles, Path(tmp), backbone_atoms=atoms, sequence=hard["champion_sequence"])
        assert Path(mpnn_out["omit_AA_jsonl"]).exists() and mpnn_out["role_counts"].get("paratope", 0) > 0
        assert Path(mpnn_out["parsed_chains_jsonl"]).exists()

    print(
        json.dumps(
            {
                "module": "scaffold_grammar",
                "ok": True,
                "uncon_gly_rate": uncon["paratope_glycine_rate"],
                "hard_gly_rate": hard["paratope_glycine_rate"],
                "zero_edit_rate": hard["zero_posthoc_edit_rate"],
                "dipole_delta": hard["hydropathy_dipole_delta"],
                "terminal_sap": sap_hard["terminal_sap"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
