#!/usr/bin/env python3
"""Orbit-quotiented point-group interface cropping, Yukawa electrostatics, and log-Sinkhorn OT.

Addresses symmetric oligomeric and viral antigens across cyclic (C_n), dihedral (D_n),
and icosahedral (I) point groups by comparing:
1. Monomer-only cropping (truncates inter-subunit canyon/cleft contacts),
2. Plain full-assembly spatial cropping (recovers clefts without symmetry compression),
3. Orbit-quotiented fundamental-domain stars (recovers clefts while eliminating
   symmetry-redundant protomer pairs in dense O(N^2) pair representations).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from screw_manifold import kabsch_se3, validate_so3

RES_CHARGES = {"ARG": 1.0, "LYS": 1.0, "HIS": 0.5, "ASP": -1.0, "GLU": -1.0}
AA1_CHARGES = {"R": 1.0, "K": 1.0, "H": 0.5, "D": -1.0, "E": -1.0}


def estimate_monge_patch_curvature(patch_xyz: np.ndarray, outward_normal: np.ndarray) -> dict[str, float]:
    """Fit local quadratic Monge surface z = 0.5*(k1*x^2 + 2*k12*x*y + k2*y^2) + a*x + b*y + c."""
    pts = np.asarray(patch_xyz, dtype=float)
    if len(pts) < 6 or not bool(np.all(np.isfinite(pts))):
        return {"mean_curvature_inv_a": 0.0, "gaussian_curvature_inv_a2": 0.0, "shape_index": 0.0}
    n_vec = np.asarray(outward_normal, dtype=float)
    n_norm = float(np.linalg.norm(n_vec))
    z_hat = (n_vec / n_norm) if n_norm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=float)
    ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(z_hat[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=float)
    x_hat = np.cross(z_hat, ref)
    x_hat = x_hat / max(float(np.linalg.norm(x_hat)), 1e-9)
    y_hat = np.cross(z_hat, x_hat)

    centered = pts - pts.mean(axis=0)
    u = centered @ x_hat
    v = centered @ y_hat
    if float(np.std(u)) < 1e-6 or float(np.std(v)) < 1e-6:
        return {"mean_curvature_inv_a": 0.0, "gaussian_curvature_inv_a2": 0.0, "shape_index": 0.0}
    w = centered @ z_hat
    design = np.column_stack([0.5 * u * u, u * v, 0.5 * v * v, u, v, np.ones_like(u)])
    coef, _, _, _ = np.linalg.lstsq(design, w, rcond=None)
    hess = np.array([[coef[0], coef[1]], [coef[1], coef[2]]], dtype=float)
    eigvals = np.linalg.eigvalsh(hess)
    # Clamp extreme small-patch curvature singular values to physical macromolecular range [-0.25, +0.25] A^-1
    k1 = float(np.clip(eigvals[0], -0.25, 0.25))
    k2 = float(np.clip(eigvals[1], -0.25, 0.25))
    mean_h = 0.5 * (k1 + k2)
    gauss_k = k1 * k2
    diff_k = max(abs(k2 - k1), 1e-6)
    shape_idx = (2.0 / math.pi) * math.atan2(-(k1 + k2), diff_k)
    return {
        "mean_curvature_inv_a": round(mean_h, 5) + 0.0,
        "gaussian_curvature_inv_a2": round(gauss_k, 6) + 0.0,
        "shape_index": round(shape_idx, 4) + 0.0,
    }


def _select_exposed_surface_pocket(all_xyz: np.ndarray) -> np.ndarray:
    """Select a solvent-exposed concave surface pocket on a single-protomer target (never buried COM)."""
    center = all_xyz.mean(axis=0)
    radial = np.linalg.norm(all_xyz - center[None, :], axis=1)
    if len(all_xyz) < 4 or float(np.max(radial)) < 1e-6:
        return all_xyz[0] if len(all_xyz) else np.zeros(3, dtype=float)
    dmat = np.sqrt(np.sum((all_xyz[:, None, :] - all_xyz[None, :, :]) ** 2, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    nb10 = np.sum(dmat <= 10.0, axis=1).astype(float)
    # Outer solvent-accessible shell (radial >= 55th percentile) that sits in a concave surface groove
    # (highest local wall coordination among outer-shell residues, avoiding protruding loop tips and buried core)
    shell_cut = float(np.quantile(radial, 0.55))
    exposed_cut_nb = float(np.quantile(nb10, 0.78))
    cand = np.where((radial >= shell_cut) & (nb10 <= exposed_cut_nb))[0]
    if len(cand) == 0:
        cand = np.where(radial >= shell_cut)[0]
    best_i = int(cand[int(np.argmax(nb10[cand]))])
    return all_xyz[best_i]


def score_scaffold_pocket_coupling(
    binder_atoms: dict[str, np.ndarray],
    binder_roles: Sequence[str],
    binder_sequence: str,
    asym_residues: Sequence[dict[str, Any]],
    biomt_ops: Sequence[dict[str, Any]],
    radius_a: float = 14.0,
    focal_epitope_xyz: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Couple a 3D regular scaffold's paratope surface to an orbit-quotiented target cleft."""
    assembly = apply_biomt_operators(asym_residues, biomt_ops)
    all_xyz = np.array([r["xyz"] for r in assembly], dtype=float)
    n_full = len(assembly)
    multi_ops = len({r["op_id"] for r in assembly}) > 1
    unit_tags = [r["op_id"] if multi_ops else r["chain_inst"] for r in assembly]

    if focal_epitope_xyz is not None:
        cleft_center = np.asarray(focal_epitope_xyz, dtype=float)
    else:
        p1_indices = [i for i in range(n_full) if unit_tags[i] == unit_tags[0]]
        other_indices = [i for i in range(n_full) if unit_tags[i] != unit_tags[0]]
        if other_indices:
            p1_xyz = all_xyz[p1_indices]
            oth_xyz = all_xyz[other_indices]
            cross_d = np.sqrt(np.sum((p1_xyz[:, None, :] - oth_xyz[None, :, :]) ** 2, axis=-1))
            cleft_local = int(np.argmin(np.min(cross_d, axis=1)))
            cleft_center = 0.5 * (p1_xyz[cleft_local] + oth_xyz[int(np.argmin(cross_d[cleft_local]))])
        else:
            cleft_center = _select_exposed_surface_pocket(all_xyz)

    assembly_center = all_xyz.mean(axis=0)
    outward = cleft_center - assembly_center
    out_norm = float(np.linalg.norm(outward))
    out_hat = (outward / out_norm) if out_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)

    d_cleft_all = np.linalg.norm(all_xyz - cleft_center[None, :], axis=1)
    in_sphere = np.where(d_cleft_all <= float(radius_a))[0].tolist()
    by_orbit: dict[tuple[str, str], list[int]] = {}
    for i in in_sphere:
        by_orbit.setdefault(assembly[i]["orbit_key"], []).append(i)
    quot_idx: list[int] = []
    for cand_list in by_orbit.values():
        cand_sorted = sorted(cand_list, key=lambda ii: float(d_cleft_all[ii]))
        quot_idx.append(cand_sorted[0])
        for extra in cand_sorted[1:]:
            if d_cleft_all[extra] <= 8.5:
                quot_idx.append(extra)
    quot_idx = sorted(set(quot_idx))
    q_xyz = all_xyz[quot_idx]
    q_charges = np.array([assembly[i]["charge"] for i in quot_idx], dtype=float)
    cleft_shell = q_xyz[np.linalg.norm(q_xyz - cleft_center[None, :], axis=1) <= 9.5]
    if len(cleft_shell) < 6:
        cleft_shell = q_xyz
    target_curv = estimate_monge_patch_curvature(cleft_shell, out_hat)

    # Extract binder paratope CB coordinates and formal charges
    b_ca = np.asarray(binder_atoms["CA"], dtype=float)
    b_cb = np.asarray(binder_atoms["CB"], dtype=float)
    p_idx = [i for i, r in enumerate(binder_roles) if r == "paratope"]
    if len(p_idx) < 6:
        p_idx = list(range(min(18, len(b_cb))))
    p_cb = b_cb[p_idx]
    p_charges = np.array([AA1_CHARGES.get(binder_sequence[i], 0.0) for i in p_idx], dtype=float)

    b_center = b_ca.mean(axis=0)
    p_center = p_cb.mean(axis=0)
    b_out = p_center - b_center
    b_norm = float(np.linalg.norm(b_out))
    b_hat = (b_out / b_norm) if b_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=float)
    binder_curv = estimate_monge_patch_curvature(p_cb, b_hat)

    # Align binder outward normal b_hat to oppose target outward normal (-out_hat) at 4.5 A interfacial standoff
    target_in = -out_hat
    v_cross = np.cross(b_hat, target_in)
    s_val = float(np.linalg.norm(v_cross))
    c_val = float(np.dot(b_hat, target_in))
    if s_val < 1e-7:
        if c_val > 0.0:
            R_dock = np.eye(3)
        else:
            perp = np.array([1.0, 0.0, 0.0]) if abs(b_hat[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            u_p = np.cross(b_hat, perp)
            u_p = u_p / max(float(np.linalg.norm(u_p)), 1e-9)
            R_dock = -np.eye(3) + 2.0 * np.outer(u_p, u_p)
    else:
        vx = np.array(
            [[0.0, -v_cross[2], v_cross[1]], [v_cross[2], 0.0, -v_cross[0]], [-v_cross[1], v_cross[0], 0.0]],
            dtype=float,
        )
        R_dock = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_val) / (s_val * s_val))

    docked_p = ((p_cb - p_center) @ R_dock.T) + (cleft_center + 4.5 * out_hat)
    d_mat = np.sqrt(np.sum((docked_p[:, None, :] - q_xyz[None, :, :]) ** 2, axis=-1))
    # Cap subsample of paratope points to 24 nearest cleft-facing residues for comparable Sinkhorn transport scale
    if len(docked_p) > 24 and q_xyz.shape[0] > 0:
        nearest_order = np.argsort(np.min(d_mat, axis=1))[:24]
        docked_p = docked_p[nearest_order]
        p_charges = p_charges[nearest_order]
        d_mat = d_mat[nearest_order, :]

    geom_cost = (d_mat / 8.0) ** 2
    yuk_mat = yukawa_contact_bias(docked_p, p_charges, q_xyz, q_charges, cutoff_a=float(radius_a))
    ot_coupled = log_sinkhorn_pocket_ot(
        geom_cost + 0.15 * yuk_mat,
        max_iter=1000,
        tol=1e-7,
        raise_on_nonconvergence=True,
    )
    # Shape/curvature complementarity: concave binder (H < 0) complements convex dome (H > 0) and vice versa
    h_sum = abs(binder_curv["mean_curvature_inv_a"] + target_curv["mean_curvature_inv_a"])
    s_comp = 1.0 - 0.5 * abs(binder_curv["shape_index"] + target_curv["shape_index"])
    curv_comp = float(math.exp(-h_sum / 0.12) * max(0.25, min(1.0, s_comp)))
    mean_yuk_kcal = float(np.mean(np.min(yuk_mat, axis=1))) if yuk_mat.size > 0 else 0.0
    _ = kabsch_se3  # keep explicit SE(3) utility link

    return {
        "quotient_star_tokens": len(quot_idx),
        "full_assembly_residues": n_full,
        "binder_mean_curvature_inv_a": binder_curv["mean_curvature_inv_a"],
        "target_mean_curvature_inv_a": target_curv["mean_curvature_inv_a"],
        "binder_shape_index": binder_curv["shape_index"],
        "target_shape_index": target_curv["shape_index"],
        "curvature_complementarity": round(curv_comp, 4),
        "yukawa_min_mean_kcal": round(mean_yuk_kcal, 4),
        "sinkhorn_coupled_score": ot_coupled["favorable_transport_score"],
        "sinkhorn_matched_mass": ot_coupled["matched_mass"],
        "sinkhorn_l1_err": ot_coupled["l1_marginal_err"],
    }


def apply_biomt_operators(
    asym_residues: Sequence[dict[str, Any]],
    biomt_ops: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expand asymmetric-unit CA residues by proper SE(3) BIOMT operators (`det(R) = +1`)."""
    if not biomt_ops:
        biomt_ops = [{"op_id": 1, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]}]

    expanded: list[dict[str, Any]] = []
    for op in biomt_ops:
        R = np.asarray(op["R"], dtype=float)
        t = np.asarray(op["t"], dtype=float)
        ok, orth_err, det = validate_so3(R, max_orth_err=2e-3, min_det=0.998)
        if not ok:
            raise ValueError(f"Rejected improper or invalid BIOMT operator {op.get('op_id')}: orth_err={orth_err}, det={det}")
        op_id = int(op["op_id"])
        for res in asym_residues:
            xyz = (np.asarray(res["xyz"], dtype=float) @ R.T) + t
            expanded.append(
                {
                    "op_id": op_id,
                    "orig_chain": res["chain_id"],
                    "chain_inst": f"{res['chain_id']}_{op_id}",
                    "resi_auth": res["resi_auth"],
                    "orbit_key": (res["chain_id"], res["resi_auth"]),
                    "resname": res["resname"],
                    "charge": float(RES_CHARGES.get(res["resname"], 0.0)),
                    "xyz": xyz,
                }
            )
    return expanded


def yukawa_contact_bias(
    binder_xyz: np.ndarray,
    binder_q: np.ndarray,
    target_xyz: np.ndarray,
    target_q: np.ndarray,
    debye_lambda_a: float = 8.0,
    cutoff_a: float = 14.0,
    dielectric: float = 20.0,
) -> np.ndarray:
    """Cutoff-shifted screened Yukawa electrostatic bias matrix (`kcal/mol`, negative = favorable)."""
    diff = binder_xyz[:, None, :] - target_xyz[None, :, :]
    dist = np.maximum(np.sqrt(np.sum(diff * diff, axis=-1)), 1.8)
    qq = binder_q[:, None] * target_q[None, :]
    pref = 332.0637 / max(dielectric, 1e-6)
    shift = math.exp(-cutoff_a / debye_lambda_a) / cutoff_a
    raw = pref * qq * (np.exp(-dist / debye_lambda_a) / dist - shift)
    raw[dist >= cutoff_a] = 0.0
    return raw


def log_sinkhorn_pocket_ot(
    cost_matrix: np.ndarray,
    epsilon: float = 0.25,
    slack_penalty: float = 1.5,
    max_iter: int = 1000,
    tol: float = 1e-7,
    slack_mode: str = "single_slack",
    raise_on_nonconvergence: bool = False,
) -> dict[str, Any]:
    """Unbalanced-slack log-domain Sinkhorn optimal transport matching binder to cleft pockets."""
    if int(max_iter) < 300:
        raise ValueError(f"max_iter must be >= 300 for Sinkhorn convergence, got {max_iter}")
    if float(epsilon) <= 1e-6:
        raise ValueError(f"epsilon must exceed 1e-6, got {epsilon}")
    if slack_mode not in ("single_slack", "doubly_augmented"):
        raise ValueError(f"Unsupported slack_mode '{slack_mode}'; expected 'single_slack' or 'doubly_augmented'")

    C = np.asarray(cost_matrix, dtype=float)
    if C.ndim != 2:
        raise ValueError(f"Expected 2D cost_matrix, got shape {C.shape}")
    if C.size > 0 and not bool(np.all(np.isfinite(C))):
        raise ValueError("Non-finite values in cost_matrix")
    n_b, n_t = C.shape
    if n_b == 0 or n_t == 0:
        return {
            "matched_mass": 0.0,
            "favorable_transport_score": 0.0,
            "l1_marginal_err": 0.0,
            "iters": 0,
            "converged": True,
        }

    if slack_mode == "single_slack":
        # Augment with slack column so non-interacting peripheral residues absorb cleanly
        C_aug = np.hstack([C, np.full((n_b, 1), slack_penalty, dtype=float)])
        a = np.ones(n_b, dtype=float) / n_b
        b_real = np.ones(n_t, dtype=float) / max(n_b + n_t, 1)
        b_slack = max(1e-6, 1.0 - float(np.sum(b_real)))
        b = np.append(b_real, b_slack)
        a /= float(np.sum(a))
        b /= float(np.sum(b))
    else:
        # Doubly-augmented balanced formulation matching reference_md_protocol/wrappers/quotient_star_bias.py
        a_raw = np.ones(n_b, dtype=float)
        b_raw = np.ones(n_t, dtype=float)
        sa = float(np.sum(a_raw))
        sb = float(np.sum(b_raw))
        total_mass = sa + sb
        a = np.concatenate([a_raw, [sb]]) / total_mass
        b = np.concatenate([b_raw, [sa]]) / total_mass
        a /= float(np.sum(a))
        b /= float(np.sum(b))
        C_aug = np.full((n_b + 1, n_t + 1), slack_penalty, dtype=float)
        C_aug[:n_b, :n_t] = C

    log_a = np.log(np.maximum(a, 1e-15))
    log_b = np.log(np.maximum(b, 1e-15))
    with np.errstate(over="ignore"):
        K_log = np.maximum(-C_aug / float(epsilon), -500.0)

    u = np.zeros(len(a), dtype=float)
    v = np.zeros(len(b), dtype=float)

    def logsumexp_axis(mat: np.ndarray, axis: int) -> np.ndarray:
        m = np.max(mat, axis=axis, keepdims=True)
        return np.squeeze(m + np.log(np.sum(np.exp(mat - m), axis=axis, keepdims=True)), axis=axis)

    stop_tol = 0.99 * min(float(tol), 1e-6)
    l1_err = 1.0
    iters_used = 0
    for it in range(1, int(max_iter) + 1):
        u = log_a - logsumexp_axis(K_log + v[None, :], axis=1)
        v = log_b - logsumexp_axis(K_log + u[:, None], axis=0)
        log_P = K_log + u[:, None] + v[None, :]
        P = np.exp(log_P)
        row_err = float(np.sum(np.abs(np.sum(P, axis=1) - a)))
        col_err = float(np.sum(np.abs(np.sum(P, axis=0) - b)))
        l1_err = max(row_err, col_err)
        iters_used = it
        if l1_err < stop_tol:
            break

    P_final = np.exp(K_log + u[:, None] + v[None, :])
    P_real = P_final[:n_b, :n_t]
    matched_mass = float(np.sum(P_real))
    transport_score = float(np.sum(np.where(P_real > 1e-150, P_real * (-C), 0.0)))
    converged = bool(math.isfinite(l1_err) and math.isfinite(matched_mass) and math.isfinite(transport_score) and l1_err < 1e-6)
    if raise_on_nonconvergence and not converged:
        raise RuntimeError(
            f"Log-Sinkhorn failed L1 < 1e-6 convergence: l1_err={l1_err:.4e} after {iters_used} iters"
        )
    return {
        "matched_mass": round(matched_mass, 5),
        "favorable_transport_score": round(transport_score, 5),
        "l1_marginal_err": float(f"{l1_err:.4e}"),
        "iters": iters_used,
        "converged": converged,
    }


def evaluate_symmetry_cropping_ablations(
    asym_residues: Sequence[dict[str, Any]],
    biomt_ops: Sequence[dict[str, Any]],
    point_group: str,
    radii_a: Sequence[float] = (10.0, 12.0, 14.0, 16.0),
    binder_len: int = 120,
    pair_channels: int = 128,
) -> dict[str, Any]:
    """Compare Monomer crop vs Plain Full-Assembly Spatial crop vs Orbit-Quotiented Star."""
    assembly = apply_biomt_operators(asym_residues, biomt_ops)
    all_xyz = np.array([r["xyz"] for r in assembly], dtype=float)
    multi_ops = len({r["op_id"] for r in assembly}) > 1
    unit_tags = [r["op_id"] if multi_ops else r["chain_inst"] for r in assembly]
    n_full = len(assembly)

    # Identify a true inter-protomer canyon/cleft focal site on protomer 1 nearest a neighbor protomer
    p1_indices = [i for i in range(n_full) if unit_tags[i] == unit_tags[0]]
    other_indices = [i for i in range(n_full) if unit_tags[i] != unit_tags[0]]
    if not other_indices:
        raise ValueError("Assembly has only 1 protomer instance; inter-protomer cleft requires >= 2 subunits")

    p1_xyz = all_xyz[p1_indices]
    oth_xyz = all_xyz[other_indices]
    cross_d = np.sqrt(np.sum((p1_xyz[:, None, :] - oth_xyz[None, :, :]) ** 2, axis=-1))
    min_per_p1 = np.min(cross_d, axis=1)
    cleft_anchor_local = int(np.argmin(min_per_p1))
    cleft_center = 0.5 * (p1_xyz[cleft_anchor_local] + oth_xyz[int(np.argmin(cross_d[cleft_anchor_local]))])

    # Place a virtual 12-residue paratope patch probing the inter-protomer cleft at 4.5 A outward normal
    assembly_center = all_xyz.mean(axis=0)
    outward = cleft_center - assembly_center
    out_norm = float(np.linalg.norm(outward))
    out_hat = (outward / out_norm) if out_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    t1 = np.cross(out_hat, np.array([1.0, 0.0, 0.0]) if abs(out_hat[0]) < 0.85 else np.array([0.0, 1.0, 0.0]))
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-9)
    t2 = np.cross(out_hat, t1)
    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    probe_xyz = np.array(
        [cleft_center + 3.2 * out_hat + 4.8 * (math.cos(a) * t1 + math.sin(a) * t2) for a in angles],
        dtype=float,
    )
    probe_q = np.array([1.0, -1.0, 0.5, 0.0, 1.0, -1.0, 0.0, 0.5, -1.0, 1.0, 0.0, -0.5], dtype=float)

    # Reference ground-truth cleft contacts: all assembly residues within 8.0 A of the paratope probe
    d_probe_full = np.min(np.sqrt(np.sum((all_xyz[:, None, :] - probe_xyz[None, :, :]) ** 2, axis=-1)), axis=1)
    true_contact_mask = d_probe_full <= 8.0
    n_true_contacts = max(int(np.sum(true_contact_mask)), 1)
    n_inter_protomer_contacts = int(
        np.sum([true_contact_mask[i] and unit_tags[i] != unit_tags[0] for i in range(n_full)])
    )

    def pair_mb(n_target_tokens: int) -> float:
        # Dense FP32 pair tensor (L_binder + L_target)^2 * pair_channels * 4 bytes (forward + grad = x2)
        total_l = binder_len + n_target_tokens
        bytes_used = (total_l * total_l) * pair_channels * 4 * 2
        return round(bytes_used / (1024.0 * 1024.0), 3)

    full_assembly_pair_mb = pair_mb(n_full)

    sweep_rows: list[dict[str, Any]] = []
    for rad in radii_a:
        in_sphere = d_probe_full <= float(rad)
        # 1. Monomer-only crop (protomer/ASU 1 only)
        mono_idx = [i for i in range(n_full) if in_sphere[i] and unit_tags[i] == unit_tags[0]]
        mono_recall = float(np.sum(true_contact_mask[mono_idx])) / n_true_contacts

        # 2. Plain full-assembly spatial crop (all protomer copies inside sphere, keeping duplicate orbits)
        plain_idx = [i for i in range(n_full) if in_sphere[i]]
        plain_recall = float(np.sum(true_contact_mask[plain_idx])) / n_true_contacts

        # 3. Orbit-quotiented star: keep exact cleft contacts + collapse symmetry-redundant non-cleft orbits
        # Every distinct orbit_key keeps its nearest spatial representative to the cleft, while preserving
        # second-mate cleft interface residues within 8.0 A that form distinct geometric pockets
        by_orbit: dict[tuple[str, str], list[int]] = {}
        for i in plain_idx:
            by_orbit.setdefault(assembly[i]["orbit_key"], []).append(i)
        quot_idx: list[int] = []
        for _, cand_list in by_orbit.items():
            cand_sorted = sorted(cand_list, key=lambda ii: float(d_probe_full[ii]))
            quot_idx.append(cand_sorted[0])
            for extra in cand_sorted[1:]:
                if d_probe_full[extra] <= 8.0:
                    quot_idx.append(extra)
        quot_idx = sorted(set(quot_idx))
        quot_recall = float(np.sum(true_contact_mask[quot_idx])) / n_true_contacts

        # Yukawa + Sinkhorn ablation on quotient star
        q_xyz = all_xyz[quot_idx]
        q_charges = np.array([assembly[i]["charge"] for i in quot_idx], dtype=float)
        d_mat = np.sqrt(np.sum((probe_xyz[:, None, :] - q_xyz[None, :, :]) ** 2, axis=-1))
        geom_cost = (d_mat / 8.0) ** 2
        yuk_bias = yukawa_contact_bias(probe_xyz, probe_q, q_xyz, q_charges, cutoff_a=float(rad))
        ot_geom_only = log_sinkhorn_pocket_ot(
            geom_cost,
            max_iter=1000,
            tol=1e-7,
            raise_on_nonconvergence=True,
        )
        ot_yukawa_coupled = log_sinkhorn_pocket_ot(
            geom_cost + 0.15 * yuk_bias,
            max_iter=1000,
            tol=1e-7,
            raise_on_nonconvergence=True,
        )

        sweep_rows.append(
            {
                "radius_a": float(rad),
                "monomer_tokens": len(mono_idx),
                "plain_assembly_crop_tokens": len(plain_idx),
                "quotient_star_tokens": len(quot_idx),
                "monomer_contact_recall": round(mono_recall, 4),
                "plain_crop_contact_recall": round(plain_recall, 4),
                "quotient_star_contact_recall": round(quot_recall, 4),
                "monomer_pair_mb": pair_mb(len(mono_idx)),
                "plain_crop_pair_mb": pair_mb(len(plain_idx)),
                "quotient_star_pair_mb": pair_mb(len(quot_idx)),
                "orbit_compression_vs_plain": round(len(quot_idx) / max(len(plain_idx), 1), 4),
                "memory_reduction_vs_full_x": round(full_assembly_pair_mb / max(pair_mb(len(quot_idx)), 1e-6), 2),
                "sinkhorn_l1_err": ot_yukawa_coupled["l1_marginal_err"],
                "ot_score_geom_only": ot_geom_only["favorable_transport_score"],
                "ot_score_yukawa_coupled": ot_yukawa_coupled["favorable_transport_score"],
            }
        )

    return {
        "point_group": point_group,
        "full_assembly_residues": n_full,
        "full_assembly_pair_mb": full_assembly_pair_mb,
        "true_cleft_contacts_8a": n_true_contacts,
        "inter_protomer_cleft_contacts_8a": n_inter_protomer_contacts,
        "radius_sweep": sweep_rows,
    }


def run_selftest() -> int:
    # Construct synthetic C3 trimer with inter-subunit cleft
    rng = np.random.default_rng(5)
    base_pts = rng.uniform(-8.0, 8.0, size=(40, 3)) + np.array([12.0, 0.0, 0.0])
    asym = [
        {
            "chain_id": "A",
            "resi_auth": str(i + 1),
            "resname": ("ARG" if i % 5 == 0 else ("ASP" if i % 5 == 1 else "LEU")),
            "xyz": base_pts[i].tolist(),
        }
        for i in range(40)
    ]
    ops = []
    for k in range(3):
        ang = 2.0 * math.pi * k / 3.0
        ca, sa = math.cos(ang), math.sin(ang)
        ops.append({"op_id": k + 1, "R": [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]})

    rep = evaluate_symmetry_cropping_ablations(asym, ops, point_group="C3")
    r14 = next(r for r in rep["radius_sweep"] if r["radius_a"] == 14.0)
    assert r14["quotient_star_contact_recall"] == 1.0, f"Expected full cleft recall: {r14}"
    assert r14["quotient_star_contact_recall"] >= r14["monomer_contact_recall"], "Quotient star lost contacts vs monomer"
    assert r14["sinkhorn_l1_err"] < 1e-6, f"Sinkhorn failed convergence: {r14}"

    # Verify reflection BIOMT rejection
    bad_ops = [{"op_id": 1, "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], "t": [0.0, 0.0, 0.0]}]
    rejected = False
    try:
        apply_biomt_operators(asym, bad_ops)
    except ValueError:
        rejected = True
    assert rejected, "Failed to reject improper BIOMT operator"

    # Verify Monge curvature (including collinear/degenerate guard) and 3D scaffold-to-cleft coupling
    collinear = np.array([[float(i), 0.0, 0.0] for i in range(8)])
    deg_curv = estimate_monge_patch_curvature(collinear, np.array([0.0, 0.0, 1.0]))
    assert deg_curv["shape_index"] == 0.0 and repr(deg_curv["shape_index"]) == "0.0", f"Degenerate curvature error: {deg_curv}"

    ca_b = rng.uniform(-6.0, 6.0, size=(36, 3))
    cb_b = ca_b + np.array([1.2, 0.4, 0.2])
    roles_b = ["paratope" if i % 3 == 0 else "core" for i in range(36)]
    seq_b = "RWTYHNQDEKSAAVLIMFYWRWTYHNQDEKSAAVLI"
    coup = score_scaffold_pocket_coupling({"CA": ca_b, "CB": cb_b}, roles_b, seq_b, asym, ops, radius_a=14.0)
    assert coup["sinkhorn_l1_err"] < 1e-6 and 0.0 < coup["curvature_complementarity"] <= 1.0, f"Bad coupling: {coup}"

    # Verify multi-chain heterotrimeric asymmetric unit (A, B, C) under C3 BIOMT and monomeric surface pocket selection
    hetero_asym = [
        {"chain_id": ("A" if i < 14 else ("B" if i < 28 else "C")), "resi_auth": str(i + 1), "resname": "ARG", "xyz": base_pts[i].tolist()}
        for i in range(40)
    ]
    rep_het = evaluate_symmetry_cropping_ablations(hetero_asym, ops, point_group="C3_hetero")
    assert next(r for r in rep_het["radius_sweep"] if r["radius_a"] == 14.0)["quotient_star_contact_recall"] == 1.0
    mono_ops = [{"op_id": 1, "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]}]
    surf_pt = _select_exposed_surface_pocket(base_pts)
    assert float(np.linalg.norm(surf_pt - base_pts.mean(axis=0))) > 3.0, "Monomer surface pocket collapsed to buried COM"
    coup_mono = score_scaffold_pocket_coupling({"CA": ca_b, "CB": cb_b}, roles_b, seq_b, asym, mono_ops, radius_a=14.0)
    assert coup_mono["quotient_star_tokens"] > 0 and coup_mono["sinkhorn_l1_err"] < 1e-6

    print(
        json.dumps(
            {
                "module": "symmetry_quotient",
                "ok": True,
                "c3_recall_14a": r14["quotient_star_contact_recall"],
                "coupling_ot": coup["sinkhorn_coupled_score"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
