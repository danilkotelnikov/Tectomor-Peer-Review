#!/usr/bin/env python3
"""Exact SE(3) Floquet-Chasles continuous screw-manifold geometry, NeRF builder, and SMC inventor.

Models, enhances, and invents regular and modular protein scaffolds across natural classes
(nanobodies, ankyrin/DARPin solenoids, affibody 3-helix bundles, PPR/HEAT repeats, RecA
filaments, TIM barrels) and unoccupied regions of the (theta, tau, R_sh) screw phase plane.
Synthesizes unbroken covalent polypeptide chains (`C-N = 1.329 A`, zero chain breaks) via
Floquet dihedral transfer operators on SE(3), Kabsch-Sander hydrogen-bond physics, steric
clash barriers across `N, CA, C, O, CB`, hydrophilic terminal capping, and tempered
Feynman-Kac Sequential Monte Carlo with Metropolis-Hastings rejuvenation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from joint_scaffold import JointScaffold

# Engh & Huber (1991) standard polypeptide covalent bond lengths (Angstrom) and angles (rad)
BOND_N_CA = 1.458
BOND_CA_C = 1.525
BOND_C_N = 1.329
BOND_C_O = 1.231
BOND_CA_CB = 1.530

ANG_C_N_CA = math.radians(121.7)
ANG_N_CA_C = math.radians(111.2)
ANG_CA_C_N = math.radians(116.2)
ANG_CA_C_O = math.radians(120.8)

# Verified 106-aa 9-strand IgV beta-sandwich VHH blueprint (4-strand sheet1 + 6-res crossover + 5-strand sheet2; 0 clashes)
_VHH_IGV_STRAND_PHI = -122.0
_VHH_IGV_STRAND_PSI = 126.0
_VHH_IGV_TURN_PHI = [-85.86, 36.9, 121.96, -105.64]
_VHH_IGV_TURN_PSI = [98.19, 26.28, 0.0, 117.19]
_VHH_IGV_XOVER_PHI = [-51.72, -116.53, 125.32, -112.15, -63.41, 130.71]
_VHH_IGV_XOVER_PSI = [3.16, 116.24, 46.05, 84.76, -128.21, 11.93]

# Verified 180-deg antiparallel 3-residue alpha-hairpin turn (zero internal clashes)
_ALPHA_HAIRPIN_PHI = [19.66, -171.80, 148.10]
_ALPHA_HAIRPIN_PSI = [146.29, -30.27, -131.97]


@dataclass(frozen=True)
class ScrewParameters:
    theta_rad: float
    theta_deg: float
    tau_a: float
    pitch_a: float
    superhelix_radius_a: float
    curvature_inv_a: float
    handedness: str
    axis_unit: tuple[float, float, float]
    orth_err: float
    det: float


def validate_so3(R: np.ndarray, max_orth_err: float = 1e-4, min_det: float = 0.9999) -> tuple[bool, float, float]:
    arr = np.asarray(R, dtype=float)
    if arr.shape != (3, 3) or not bool(np.all(np.isfinite(arr))):
        return False, float("nan"), float("nan")
    orth_err = float(np.max(np.abs(arr.T @ arr - np.eye(3))))
    det = float(np.linalg.det(arr))
    ok = bool(np.isfinite(orth_err) and np.isfinite(det) and orth_err <= max_orth_err and det >= min_det)
    return ok, orth_err, det


def kabsch_se3(source_xyz: np.ndarray, target_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute proper SE(3) transform `(R, t, rmsd)` mapping `source_xyz` -> `R @ p + t`."""
    P = np.asarray(source_xyz, dtype=float)
    Q = np.asarray(target_xyz, dtype=float)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or len(P) < 3:
        raise ValueError(f"Expected matching (N>=3, 3) arrays, got {P.shape} vs {Q.shape}")
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(Q))):
        raise ValueError("Non-finite coordinates in kabsch_se3")
    pm = P.mean(axis=0)
    qm = Q.mean(axis=0)
    H = (P - pm).T @ (Q - qm)
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if float(np.linalg.det(U) * np.linalg.det(Vt)) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    ok, orth_err, det = validate_so3(R)
    if not ok:
        raise ValueError(f"Improper or degenerate rotation: orth_err={orth_err}, det={det}")
    t = qm - (R @ pm)
    aligned = (P @ R.T) + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return R, t, rmsd


def rodrigues_so3(axis: np.ndarray, theta_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        raise ValueError("Zero screw axis vector")
    u = u / norm
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=float)
    return np.eye(3) + math.sin(theta_rad) * K + (1.0 - math.cos(theta_rad)) * (K @ K)


def decompose_screw_se3(
    R: np.ndarray,
    t: np.ndarray,
    motif_centroid: np.ndarray,
    reference_axis: np.ndarray | None = None,
) -> ScrewParameters:
    """Decompose proper `(R, t)` in SE(3) into Chasles screw invariants `(theta, tau, R_sh, kappa)`."""
    ok, orth_err, det = validate_so3(R)
    if not ok:
        raise ValueError(f"Refusing screw decomposition on non-SO(3) matrix: orth_err={orth_err}, det={det}")
    t_vec = np.asarray(t, dtype=float)
    c_vec = np.asarray(motif_centroid, dtype=float)

    cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    abs_theta = math.acos(cos_theta)

    if abs_theta < 1e-6:
        t_norm = float(np.linalg.norm(t_vec))
        u = (t_vec / t_norm) if t_norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)
        return ScrewParameters(
            theta_rad=0.0,
            theta_deg=0.0,
            tau_a=t_norm,
            pitch_a=float("inf"),
            superhelix_radius_a=0.0,
            curvature_inv_a=0.0,
            handedness="translational",
            axis_unit=(float(u[0]), float(u[1]), float(u[2])),
            orth_err=orth_err,
            det=det,
        )

    if abs(math.pi - abs_theta) < 1e-4:
        eigvals, eigvecs = np.linalg.eig(R)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        u = np.real(eigvecs[:, idx])
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        theta_signed = math.pi
    else:
        skew = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
        s_norm = float(np.linalg.norm(skew))
        u = skew / max(s_norm, 1e-12)
        theta_signed = abs_theta

    if reference_axis is not None:
        ref = np.asarray(reference_axis, dtype=float)
        if float(np.dot(u, ref)) < 0.0:
            u = -u
            theta_signed = -theta_signed
    else:
        tau_raw = float(np.dot(t_vec, u))
        if tau_raw < -1e-4:
            u = -u
            theta_signed = -theta_signed
        elif abs(tau_raw) <= 1e-4 and u[2] < 0.0:
            u = -u
            theta_signed = -theta_signed

    tau = float(np.dot(t_vec, u))
    t_perp = t_vec - tau * u
    half_cot = 1.0 / math.tan(0.5 * theta_signed) if abs(math.sin(0.5 * theta_signed)) > 1e-7 else 0.0
    p0 = 0.5 * (t_perp + half_cot * np.cross(u, t_perp))
    rel = c_vec - p0
    radial_vec = rel - float(np.dot(rel, u)) * u
    r_sh = float(np.linalg.norm(radial_vec))

    pitch = (2.0 * math.pi * abs(tau) / max(abs(theta_signed), 1e-8)) if abs(tau) > 1e-3 else 0.0
    denom = r_sh * r_sh + (tau / max(abs(theta_signed), 1e-8)) ** 2
    curvature = (r_sh / denom) if denom > 1e-8 else 0.0
    if abs(tau) <= 0.05:
        handed = "cyclic_closed"
    elif theta_signed > 0.0:
        handed = "right_handed"
    else:
        handed = "left_handed"

    return ScrewParameters(
        theta_rad=round(theta_signed, 6),
        theta_deg=round(math.degrees(theta_signed), 4),
        tau_a=round(tau, 5),
        pitch_a=round(pitch, 4) if math.isfinite(pitch) else 9999.0,
        superhelix_radius_a=round(r_sh, 4),
        curvature_inv_a=round(curvature, 6),
        handedness=handed,
        axis_unit=(round(float(u[0]), 6), round(float(u[1]), 6), round(float(u[2]), 6)),
        orth_err=orth_err,
        det=det,
    )


def nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, bond_angle_rad: float, torsion_rad: float) -> np.ndarray:
    """Natural Extension Reference Frame placement of atom D from (A, B, C)."""
    bc = c - b
    bc_x, bc_y, bc_z = float(bc[0]), float(bc[1]), float(bc[2])
    bc_norm = max(math.sqrt(bc_x * bc_x + bc_y * bc_y + bc_z * bc_z), 1e-12)
    bc_hat = bc / bc_norm
    ab = b - a
    n = np.cross(ab, bc_hat)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-10:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(bc_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(fallback, bc_hat)
        n_norm = float(np.linalg.norm(n))
    n_hat = n / max(n_norm, 1e-12)
    m_hat = np.cross(n_hat, bc_hat)
    theta_ext = math.pi - bond_angle_rad
    sin_th = math.sin(theta_ext)
    dx = bond_len * math.cos(theta_ext)
    dy = bond_len * sin_th * math.cos(torsion_rad)
    dz = bond_len * sin_th * math.sin(torsion_rad)
    return c + dx * bc_hat + dy * m_hat + dz * n_hat


def reconstruct_virtual_cb(n_xyz: Sequence[float], ca_xyz: Sequence[float], c_xyz: Sequence[float]) -> np.ndarray:
    """Reconstruct exact L-amino-acid tetrahedral virtual C-beta from (N, CA, C) via NeRF."""
    return nerf_place(
        np.asarray(c_xyz, dtype=float),
        np.asarray(n_xyz, dtype=float),
        np.asarray(ca_xyz, dtype=float),
        BOND_CA_CB,
        math.radians(110.5),
        math.radians(-122.6),
    )


def build_nerf_polypeptide(phi_deg: Sequence[float], psi_deg: Sequence[float], omega_deg: float = 180.0) -> dict[str, np.ndarray]:
    """Construct exact continuous all-backbone `(N, CA, C, O, CB)` coordinates (`C-N = 1.329 A` everywhere)."""
    n_res = len(phi_deg)
    if n_res != len(psi_deg) or n_res < 3:
        raise ValueError("phi_deg and psi_deg must have equal length >= 3")

    N_xyz = np.zeros((n_res, 3), dtype=float)
    CA_xyz = np.zeros((n_res, 3), dtype=float)
    C_xyz = np.zeros((n_res, 3), dtype=float)
    O_xyz = np.zeros((n_res, 3), dtype=float)
    CB_xyz = np.zeros((n_res, 3), dtype=float)

    N_xyz[0] = np.array([0.0, 0.0, 0.0], dtype=float)
    CA_xyz[0] = np.array([BOND_N_CA, 0.0, 0.0], dtype=float)
    theta0 = math.pi - ANG_N_CA_C
    C_xyz[0] = CA_xyz[0] + np.array([BOND_CA_C * math.cos(theta0), BOND_CA_C * math.sin(theta0), 0.0], dtype=float)

    omega_rad = math.radians(omega_deg)
    cb_ang = math.radians(110.5)
    cb_tor = math.radians(-122.6)
    psi_prev = 0.0

    for i in range(n_res):
        phi_r = math.radians(float(phi_deg[i]))
        psi_r = math.radians(float(psi_deg[i]))
        if i > 0:
            N_xyz[i] = nerf_place(N_xyz[i - 1], CA_xyz[i - 1], C_xyz[i - 1], BOND_C_N, ANG_CA_C_N, psi_prev)
            CA_xyz[i] = nerf_place(CA_xyz[i - 1], C_xyz[i - 1], N_xyz[i], BOND_N_CA, ANG_C_N_CA, omega_rad)
            C_xyz[i] = nerf_place(C_xyz[i - 1], N_xyz[i], CA_xyz[i], BOND_CA_C, ANG_N_CA_C, phi_r)
        O_xyz[i] = nerf_place(N_xyz[i], CA_xyz[i], C_xyz[i], BOND_C_O, ANG_CA_C_O, psi_r + math.pi)
        CB_xyz[i] = nerf_place(C_xyz[i], N_xyz[i], CA_xyz[i], BOND_CA_CB, cb_ang, cb_tor)
        psi_prev = psi_r

    return {"N": N_xyz, "CA": CA_xyz, "C": C_xyz, "O": O_xyz, "CB": CB_xyz}


def canonicalize_along_screw_axis(atoms: dict[str, np.ndarray], axis_unit: Sequence[float]) -> dict[str, np.ndarray]:
    """Rigidly rotate and center coordinates in SE(3) (`det = +1`) so the screw axis aligns with `+Z`."""
    u = np.asarray(axis_unit, dtype=float)
    un = float(np.linalg.norm(u))
    z_hat = (u / un) if un > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)
    ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(z_hat[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=float)
    x_hat = np.cross(ref, z_hat)
    x_hat = x_hat / max(float(np.linalg.norm(x_hat)), 1e-12)
    y_hat = np.cross(z_hat, x_hat)
    R_can = np.vstack([x_hat, y_hat, z_hat])
    if float(np.linalg.det(R_can)) < 0.0:
        R_can[0, :] *= -1.0
    center = atoms["CA"].mean(axis=0)
    return {k: (v - center) @ R_can.T for k, v in atoms.items()}


def orient_unit_principal_frame(unit_atoms: dict[str, np.ndarray], barrel_stave: bool = False) -> dict[str, np.ndarray]:
    """Align repeat motif inertia axes (`barrel_stave=False` stacks flat rungs along +Z; `True` stands staves along +Z)."""
    ca = unit_atoms["CA"]
    mean_ca = ca.mean(axis=0)
    centered_ca = ca - mean_ca
    cov = (centered_ca.T @ centered_ca) / max(len(ca), 1)
    _, eigvecs = np.linalg.eigh(cov)
    if barrel_stave:
        R_align = np.column_stack([eigvecs[:, 1], eigvecs[:, 0], eigvecs[:, 2]]).T
    else:
        R_align = np.column_stack([eigvecs[:, 1], eigvecs[:, 2], eigvecs[:, 0]]).T
    if float(np.linalg.det(R_align)) < 0.0:
        R_align[0, :] *= -1.0
    return {k: (v - mean_ca) @ R_align.T for k, v in unit_atoms.items()}


def assemble_screw_repeats(
    unit_atoms: dict[str, np.ndarray],
    n_repeats: int,
    theta_deg: float,
    tau_a: float,
    radius_a: float,
    tilt_deg: float = 0.0,
    force_barrel_stave: bool | None = None,
) -> dict[str, np.ndarray]:
    """Place `n_repeats` rigid copies along an SE(3) screw lattice (used for oligomeric staves & rigid-block ablations)."""
    if n_repeats < 2:
        raise ValueError("n_repeats must be >= 2")
    barrel_stave = (
        force_barrel_stave
        if force_barrel_stave is not None
        else (abs(tau_a) < 1e-4 or (abs(theta_deg) >= 100.0 and abs(tau_a) <= 2.6))
    )
    aligned_unit = orient_unit_principal_frame(unit_atoms, barrel_stave=barrel_stave)
    tilt_R = rodrigues_so3(np.array([1.0, 0.0, 0.0]), math.radians(tilt_deg))
    offset = np.array([radius_a, 0.0, 0.0], dtype=float)

    placed: dict[str, list[np.ndarray]] = {k: [] for k in aligned_unit}
    axis_z = np.array([0.0, 0.0, 1.0], dtype=float)
    theta_rad = math.radians(theta_deg)

    for m in range(n_repeats):
        Rm = rodrigues_so3(axis_z, m * theta_rad)
        tm = np.array([0.0, 0.0, m * tau_a], dtype=float)
        for atom_name, coords in aligned_unit.items():
            local = (coords @ tilt_R.T) + offset
            step_xyz = (local @ Rm.T) + tm
            placed[atom_name].append(step_xyz)

    return {k: np.vstack(v) for k, v in placed.items()}


def measure_peptide_bond_continuity(atoms: dict[str, np.ndarray], cyclic_macrocycle: bool = False) -> dict[str, Any]:
    """Audit covalent `C_i - N_{i+1}` peptide bond lengths (`1.329 A` ideal) across the backbone."""
    N = atoms["N"]
    C = atoms["C"]
    dists = np.linalg.norm(C[:-1] - N[1:], axis=1)
    head_tail_a = float(np.linalg.norm(C[-1] - N[0]))
    if cyclic_macrocycle:
        all_d = np.append(dists, head_tail_a)
    else:
        all_d = dists
    errs = np.abs(all_d - BOND_C_N)
    breaks = int(np.sum(all_d > 1.65))
    return {
        "n_junctions": int(len(all_d)),
        "mean_cn_bond_a": round(float(np.mean(all_d)), 4),
        "max_cn_bond_err_a": round(float(np.max(errs)), 5),
        "chain_breaks_gt_1p65a": breaks,
        "head_to_tail_cn_a": round(head_tail_a, 4),
    }


def compute_dssp_hbonds(atoms: dict[str, np.ndarray]) -> dict[str, Any]:
    """Vectorized Kabsch-Sander (1983) electrostatic backbone hydrogen bonds (`E_HB < -0.5 kcal/mol`)."""
    N = atoms["N"]
    CA = atoms["CA"]
    C = atoms["C"]
    O = atoms["O"]
    n_res = len(N)
    if n_res < 4:
        return {
            "hbond_count": 0,
            "inter_unit_hbonds": 0,
            "total_energy_kcal": 0.0,
            "mean_energy_per_res_kcal": 0.0,
            "strongest_hbond_kcal": 0.0,
        }

    v1 = N[1:] - C[:-1]
    v2 = N[1:] - CA[1:]
    n1 = np.linalg.norm(v1, axis=1, keepdims=True)
    n2 = np.linalg.norm(v2, axis=1, keepdims=True)
    bis = (v1 / np.maximum(n1, 1e-9)) + (v2 / np.maximum(n2, 1e-9))
    bn = np.maximum(np.linalg.norm(bis, axis=1, keepdims=True), 1e-9)
    H_don = N[1:] + 1.01 * (bis / bn)
    valid_don = (n1[:, 0] < 3.0) & (n2[:, 0] > 1e-6)

    nd = N[1:][:, None, :]
    hd = H_don[:, None, :]
    co = O[None, :, :]
    cc = C[None, :, :]

    r_on_raw = np.linalg.norm(co - nd, axis=-1)
    d_idx = np.arange(1, n_res)[:, None]
    a_idx = np.arange(n_res)[None, :]
    near_mask = (np.abs(d_idx - a_idx) >= 2) & (r_on_raw < 5.2) & valid_don[:, None]

    r_on = np.maximum(r_on_raw, 0.5)
    r_ch = np.maximum(np.linalg.norm(cc - hd, axis=-1), 0.5)
    r_oh = np.maximum(np.linalg.norm(co - hd, axis=-1), 0.5)
    r_cn = np.maximum(np.linalg.norm(cc - nd, axis=-1), 0.5)

    const = 0.42 * 0.20 * 332.0  # 27.888 kcal*A/mol
    e_mat = np.where(near_mask, const * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn), 0.0)
    best_per_donor = np.min(e_mat, axis=1)
    strong_don = best_per_donor < -0.5

    hbond_count = int(np.sum(strong_don))
    total_e = float(np.sum(best_per_donor[strong_don])) if hbond_count > 0 else 0.0
    min_e = float(np.min(best_per_donor)) if hbond_count > 0 else 0.0
    inter_mask = (e_mat < -0.5) & (np.abs(d_idx - a_idx) >= 12)
    inter_unit_hbonds = int(np.sum(np.any(inter_mask, axis=1)))

    return {
        "hbond_count": hbond_count,
        "inter_unit_hbonds": inter_unit_hbonds,
        "total_energy_kcal": round(total_e, 3),
        "mean_energy_per_res_kcal": round(total_e / max(n_res, 1), 4),
        "strongest_hbond_kcal": round(min_e, 3),
    }


def count_backbone_clashes(
    atoms: dict[str, np.ndarray],
    clash_cutoff_a: float = 2.35,
    cyclic_macrocycle: bool = False,
) -> tuple[int, float]:
    """Count non-bonded heavy-atom clashes (`N, CA, C, O, CB`, sequence sep `>= 2`) below `clash_cutoff_a`."""
    atom_keys = ("N", "CA", "C", "O", "CB")
    n_res = len(atoms["CA"])
    pts = np.vstack([atoms[k] for k in atom_keys])
    if not bool(np.all(np.isfinite(pts))):
        raise ValueError("Non-finite backbone coordinates in count_backbone_clashes")
    res_idx = np.tile(np.arange(n_res), len(atom_keys))
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    raw_sep = np.abs(res_idx[:, None] - res_idx[None, :])
    if cyclic_macrocycle:
        sep = np.minimum(raw_sep, n_res - raw_sep) >= 2
    else:
        sep = raw_sep >= 2
    upper = np.triu(sep, k=1)
    valid_d = dist[upper]
    if len(valid_d) == 0:
        return 0, 99.9
    clashes = int(np.sum(valid_d < clash_cutoff_a))
    min_d = float(np.min(valid_d))
    return clashes, round(min_d, 4)


def compute_cap_shielding(
    atoms: dict[str, np.ndarray],
    unit_len: int,
    n_repeats: int,
    cyclic_macrocycle: bool = False,
) -> dict[str, float]:
    """Measure 10 A CA burial neighbor counts (plus SE) of internal repeats vs N/C terminal capping units."""
    ca = atoms["CA"]
    n_res = len(ca)
    diff = ca[:, None, :] - ca[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    neighbors = np.sum(dmat < 10.0, axis=1).astype(float)

    if cyclic_macrocycle or n_repeats <= 2:
        mean_all = float(np.mean(neighbors))
        se_all = float(np.std(neighbors, ddof=1)) / math.sqrt(max(n_res, 1))
        if cyclic_macrocycle:
            return {
                "internal_mean_neighbors_10a": round(mean_all, 3),
                "internal_se_neighbors_10a": round(se_all, 3),
                "terminal_mean_neighbors_10a": round(mean_all, 3),
                "terminal_se_neighbors_10a": round(se_all, 3),
                "uncapped_exposure_fraction": 0.0,
                "capped_hydrophilic_shield_score": 1.0,
            }
        cap_k = max(8, n_res // 4)
        core_arr = neighbors[cap_k : n_res - cap_k]
        term_arr = np.concatenate([neighbors[:cap_k], neighbors[n_res - cap_k :]])
    else:
        core_arr = neighbors[unit_len : (n_repeats - 1) * unit_len]
        term_arr = np.concatenate([neighbors[:unit_len], neighbors[(n_repeats - 1) * unit_len : n_repeats * unit_len]])

    int_mean = float(np.mean(core_arr))
    int_se = float(np.std(core_arr, ddof=1)) / math.sqrt(max(len(core_arr), 1))
    cap_mean = float(np.mean(term_arr))
    cap_se = float(np.std(term_arr, ddof=1)) / math.sqrt(max(len(term_arr), 1))
    exposure_fraction = max(0.0, min(1.0, 1.0 - cap_mean / max(int_mean, 1.0)))
    polar_cap_shield_score = round(1.0 - 0.35 * exposure_fraction, 4)
    return {
        "internal_mean_neighbors_10a": round(int_mean, 3),
        "internal_se_neighbors_10a": round(int_se, 3),
        "terminal_mean_neighbors_10a": round(cap_mean, 3),
        "terminal_se_neighbors_10a": round(cap_se, 3),
        "uncapped_exposure_fraction": round(exposure_fraction, 4),
        "capped_hydrophilic_shield_score": polar_cap_shield_score,
    }


def verify_screw_cycle_consistency(
    atoms: dict[str, np.ndarray],
    unit_len: int,
    n_repeats: int,
    target_theta_deg: float,
    target_tau_a: float,
) -> dict[str, float]:
    """Cycle-consistency operator T_sc: re-fit inter-repeat SE(3) transforms and measure closure defect."""
    ca = atoms["CA"]
    if n_repeats < 2:
        # Single-domain bundle (e.g., 58-aa 3-helix bundle): verify H1 -> H3 screw self-consistency
        seg_a = ca[:16]
        seg_b = ca[-16:]
        R, t, rmsd = kabsch_se3(seg_a, seg_b)
        sp = decompose_screw_se3(R, t, seg_a.mean(axis=0))
        return {
            "recovered_theta_deg": round(sp.theta_deg, 5),
            "recovered_tau_a": round(sp.tau_a, 5),
            "theta_abs_err_deg": round(abs(sp.theta_deg - target_theta_deg), 6),
            "tau_abs_err_a": round(abs(sp.tau_a - target_tau_a), 6),
            "inter_repeat_kabsch_rmsd_a": round(rmsd, 6),
        }

    thetas: list[float] = []
    taus: list[float] = []
    rmsds: list[float] = []
    ref_axis: np.ndarray | None = np.array([0.0, 0.0, 1.0], dtype=float)
    for m in range(n_repeats - 1):
        seg_a = ca[m * unit_len : (m + 1) * unit_len]
        seg_b = ca[(m + 1) * unit_len : (m + 2) * unit_len]
        R, t, rmsd = kabsch_se3(seg_a, seg_b)
        sp = decompose_screw_se3(R, t, seg_a.mean(axis=0), reference_axis=ref_axis)
        thetas.append(sp.theta_deg)
        taus.append(sp.tau_a)
        rmsds.append(rmsd)

    mean_th = float(np.mean(thetas))
    mean_tau = float(np.mean(taus))
    theta_err = abs(mean_th - target_theta_deg)
    tau_err = abs(mean_tau - target_tau_a)
    max_rmsd = float(np.max(rmsds))
    return {
        "recovered_theta_deg": round(mean_th, 5),
        "recovered_tau_a": round(mean_tau, 5),
        "theta_abs_err_deg": round(theta_err, 6),
        "tau_abs_err_a": round(tau_err, 6),
        "inter_repeat_kabsch_rmsd_a": round(max_rmsd, 6),
    }


def _hinge_indices_for_ss(ss: str) -> list[int]:
    n = len(ss)
    if n < 3:
        return list(range(n))
    turns = [i for i, ch in enumerate(ss) if ch in ("T", "L")]
    if len(turns) >= 3:
        return turns[-3:]
    return [n - 3, n - 2, n - 1]


def motif_torsions(
    architecture: str,
    hinge_delta: Sequence[float] | None = None,
    blueprint: Mapping[str, Any] | None = None,
) -> tuple[list[float], list[float], str]:
    """Continuous covalent Floquet dihedral blueprints with steerable 6-DOF turn perturbations."""
    d = [float(x) for x in hinge_delta] if hinge_delta is not None else [0.0] * 6
    while len(d) < 6:
        d.append(0.0)

    if blueprint is not None:
        phi = [float(x) for x in blueprint["unit_phi_deg"]]
        psi = [float(x) for x in blueprint["unit_psi_deg"]]
        if len(phi) != len(psi) or len(phi) < 3:
            raise ValueError("Blueprint unit_phi_deg and unit_psi_deg must have equal length >= 3")
        ss_raw = str(blueprint.get("secondary_structure_unit") or blueprint.get("secondary_structure") or ("H" * len(phi)))
        if len(ss_raw) < len(phi):
            ss_raw = ss_raw + ("L" * (len(phi) - len(ss_raw)))
        ss = ss_raw[: len(phi)]
        h_idx = _hinge_indices_for_ss(ss)
        for k, idx_h in enumerate(h_idx[:3]):
            phi[idx_h] += d[k]
            psi[idx_h] += d[3 + k]
        return phi, psi, ss

    if architecture == "TM-AlphaSol-L28":
        # 28-aa left-handed antiparallel alpha-hairpin solenoid: H1(11) + hairpin(3) + H2(11) + linker(3)
        lnk_phi = [177.76 + d[0], 82.63 + d[1], -97.57 + d[2]]
        lnk_psi = [-29.15 + d[3], 46.44 + d[4], 171.66 + d[5]]
        phi = [-62.0] * 11 + _ALPHA_HAIRPIN_PHI + [-62.0] * 11 + lnk_phi
        psi = [-42.0] * 11 + _ALPHA_HAIRPIN_PSI + [-42.0] * 11 + lnk_psi
        ss = "H" * 11 + "TTT" + "H" * 11 + "LLL"
    elif architecture == "TM-BetaPrism-Cap24":
        # 24-aa left-handed parallel triangular beta-prism solenoid: 3*(E5 + T3) at ~5.0 A cross-beta rise
        t_corn_phi = [-97.34, -57.41, -128.39]
        t_corn_psi = [138.65, -44.91, -102.43]
        t3_phi = [-88.49 + d[0], -50.73 + d[1], -170.59 + d[2]]
        t3_psi = [136.32 + d[3], -9.51 + d[4], -90.51 + d[5]]
        phi = ([-124.0] * 5 + t_corn_phi) * 2 + [-124.0] * 5 + t3_phi
        psi = ([130.0] * 5 + t_corn_psi) * 2 + [130.0] * 5 + t3_psi
        ss = ("EEEEE" + "TTT") * 3
    elif architecture == "TM-HeliTriad-39":
        # 39-aa right-handed 3-helix ARM-like superhelical ribbon: H1(10)+hp(3)+H2(10)+t2(3)+H3(10)+lnk(3)
        t2_phi = [-64.32, -24.61, 81.25]
        t2_psi = [41.85, 119.52, 164.47]
        lnk_phi = [-152.03 + d[0], -66.61 + d[1], -60.77 + d[2]]
        lnk_psi = [121.03 + d[3], 144.82 + d[4], 26.95 + d[5]]
        phi = [-63.0] * 10 + _ALPHA_HAIRPIN_PHI + [-63.0] * 10 + t2_phi + [-63.0] * 10 + lnk_phi
        psi = [-41.0] * 10 + _ALPHA_HAIRPIN_PSI + [-41.0] * 10 + t2_psi + [-41.0] * 10 + lnk_psi
        ss = ("H" * 10 + "TTT") * 3
    elif architecture == "TM-Toroid-C6":
        # 26-aa closed C6 macrocyclic (beta/alpha)_6 toroidal crown: E(6) + ba_turn(3) + H(13) + loop(4)
        ba_phi = [58.10, 45.34, 59.28]
        ba_psi = [168.31, 134.46, 74.79]
        lp_phi = [70.56 + 0.25 * d[0], 63.14 + 0.25 * d[1], 70.00 + 0.25 * d[2], 41.41]
        lp_psi = [153.19 + 0.25 * d[3], 85.13 + 0.25 * d[4], -88.30 + 0.25 * d[5], 88.77]
        phi = [-124.0] * 6 + ba_phi + [-62.0] * 13 + lp_phi
        psi = [132.0] * 6 + ba_psi + [-42.0] * 13 + lp_psi
        ss = "EEEEEE" + "TTT" + "H" * 13 + "LLLL"
    elif architecture == "DARPin-Ankyrin-33":
        # 33-aa right-handed antiparallel ankyrin repeat solenoid: H1(14) + hp(3) + H2(13) + loop(3)
        lnk_phi = [-105.18 + d[0], -96.83 + d[1], 158.96 + d[2]]
        lnk_psi = [-66.31 + d[3], -106.98 + d[4], -17.59 + d[5]]
        phi = [-62.0] * 14 + _ALPHA_HAIRPIN_PHI + [-62.0] * 13 + lnk_phi
        psi = [-42.0] * 14 + _ALPHA_HAIRPIN_PSI + [-42.0] * 13 + lnk_psi
        ss = "H" * 14 + "TTT" + "H" * 13 + "LLL"
    elif architecture in ("Affibody-3HB-58", "Affibody-3HB-57"):
        # 58-aa continuous single-chain antiparallel 3-helix Z-domain bundle: H1(16)+T1(4)+H2(16)+T2(4)+H3(18)
        t1_phi = [-0.58 + d[0], 73.88 + d[1], 129.46, 32.18 + d[2]]
        t2_phi = [99.01, -0.83 + d[3], -76.72, -107.13]
        t1_psi = [-124.03 + d[4], -59.91, -142.89, -125.11]
        t2_psi = [-37.40, 86.23 + d[5], -23.85, 177.62]
        phi = [-62.0] * 16 + t1_phi + [-62.0] * 16 + t2_phi + [-62.0] * 18
        psi = [-42.0] * 16 + t1_psi + [-42.0] * 16 + t2_psi + [-42.0] * 18
        ss = "H" * 16 + "TTTT" + "H" * 16 + "TTTT" + "H" * 18
    elif architecture == "TM-VHH-IgV":
        # 106-aa 9-strand IgV beta-sandwich VHH: 4-strand sheet1 + 6-res crossover loop + 5-strand sheet2
        xv_phi = [
            _VHH_IGV_XOVER_PHI[0] + 0.35 * d[0],
            _VHH_IGV_XOVER_PHI[1] + 0.35 * d[1],
            _VHH_IGV_XOVER_PHI[2] + 0.35 * d[2],
            _VHH_IGV_XOVER_PHI[3],
            _VHH_IGV_XOVER_PHI[4],
            _VHH_IGV_XOVER_PHI[5],
        ]
        xv_psi = [
            _VHH_IGV_XOVER_PSI[0] + 0.35 * d[3],
            _VHH_IGV_XOVER_PSI[1] + 0.35 * d[4],
            _VHH_IGV_XOVER_PSI[2] + 0.35 * d[5],
            _VHH_IGV_XOVER_PSI[3],
            _VHH_IGV_XOVER_PSI[4],
            _VHH_IGV_XOVER_PSI[5],
        ]
        sh1_phi = ([_VHH_IGV_STRAND_PHI] * 8 + _VHH_IGV_TURN_PHI) * 3 + [_VHH_IGV_STRAND_PHI] * 8
        sh1_psi = ([_VHH_IGV_STRAND_PSI] * 8 + _VHH_IGV_TURN_PSI) * 3 + [_VHH_IGV_STRAND_PSI] * 8
        sh2_phi = ([_VHH_IGV_STRAND_PHI] * 8 + _VHH_IGV_TURN_PHI) * 4 + [_VHH_IGV_STRAND_PHI] * 8
        sh2_psi = ([_VHH_IGV_STRAND_PSI] * 8 + _VHH_IGV_TURN_PSI) * 4 + [_VHH_IGV_STRAND_PSI] * 8
        phi = sh1_phi + xv_phi + sh2_phi
        psi = sh1_psi + xv_psi + sh2_psi
        ss = (("E" * 8 + "TTTT") * 3 + "E" * 8) + "LLLLLL" + (("E" * 8 + "TTTT") * 4 + "E" * 8)
    else:
        raise ValueError(f"Unknown architecture blueprint: {architecture}")
    return phi, psi, ss


def synthesize_floquet_repeat_chain(
    architecture: str,
    n_repeats: int,
    hinge_delta: Sequence[float] | None = None,
    blueprint: Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], ScrewParameters, str, int, int]:
    """Synthesize unbroken covalent polypeptide via Floquet dihedral repetition and canonicalize along +Z."""
    phi_u, psi_u, ss = motif_torsions(architecture, hinge_delta=hinge_delta, blueprint=blueprint)
    if blueprint is not None:
        is_single_bundle = int(blueprint.get("n_repeats", n_repeats)) == 1
    else:
        is_single_bundle = architecture in ("Affibody-3HB-58", "Affibody-3HB-57", "TM-VHH-IgV")
    eff_repeats = 1 if is_single_bundle else max(2, int(n_repeats))
    unit_len = len(phi_u)

    raw_atoms = build_nerf_polypeptide(phi_u * eff_repeats, psi_u * eff_repeats)
    if is_single_bundle:
        seg_k = min(16, max(3, unit_len // 3))
        R, t, _ = kabsch_se3(raw_atoms["CA"][:seg_k], raw_atoms["CA"][-seg_k:])
        sp_raw = decompose_screw_se3(R, t, raw_atoms["CA"][:seg_k].mean(axis=0))
        can_atoms = canonicalize_along_screw_axis(raw_atoms, sp_raw.axis_unit)
        R_c, t_c, _ = kabsch_se3(can_atoms["CA"][:seg_k], can_atoms["CA"][-seg_k:])
        sp = decompose_screw_se3(R_c, t_c, can_atoms["CA"][:seg_k].mean(axis=0), reference_axis=np.array([0.0, 0.0, 1.0]))
    else:
        R, t, _ = kabsch_se3(raw_atoms["CA"][:unit_len], raw_atoms["CA"][unit_len : 2 * unit_len])
        sp_raw = decompose_screw_se3(R, t, raw_atoms["CA"][:unit_len].mean(axis=0))
        axis_align = np.array(sp_raw.axis_unit, dtype=float)
        # Ensure Toroid-C6 canonicalizes with +60 deg right-handed convention around +Z
        if (architecture == "TM-Toroid-C6" or (blueprint is not None and blueprint.get("handedness") == "cyclic_closed")) and sp_raw.theta_deg < 0.0:
            axis_align = -axis_align
        can_atoms = canonicalize_along_screw_axis(raw_atoms, axis_align)
        R_c, t_c, _ = kabsch_se3(can_atoms["CA"][:unit_len], can_atoms["CA"][unit_len : 2 * unit_len])
        sp = decompose_screw_se3(R_c, t_c, can_atoms["CA"][:unit_len].mean(axis=0), reference_axis=np.array([0.0, 0.0, 1.0]))

    return can_atoms, sp, ss, unit_len, eff_repeats


def _circ_blend_deg(ang: float, target: float, w: float) -> float:
    diff = ((target - ang + 180.0) % 360.0) - 180.0
    return ((ang + w * diff + 180.0) % 360.0) - 180.0


def _ss_regularize_blueprint(blueprint: Mapping[str, Any], blend_w: float) -> dict[str, Any]:
    """Apply SS-conditioned dihedral regularization preserving unit length, SS, and topology."""
    phi = [float(x) for x in blueprint["unit_phi_deg"]]
    psi = [float(x) for x in blueprint["unit_psi_deg"]]
    ss_raw = str(blueprint.get("secondary_structure_unit") or blueprint.get("secondary_structure") or ("H" * len(phi)))
    if len(ss_raw) < len(phi):
        ss_raw = ss_raw + ("L" * (len(phi) - len(ss_raw)))
    ss = ss_raw[: len(phi)]

    reg_phi: list[float] = []
    reg_psi: list[float] = []
    for i, (ph, ps, s_ch) in enumerate(zip(phi, psi, ss)):
        if s_ch == "H":
            reg_phi.append(_circ_blend_deg(ph, -62.0, blend_w))
            reg_psi.append(_circ_blend_deg(ps, -42.0, blend_w))
        elif s_ch == "E":
            reg_phi.append(_circ_blend_deg(ph, -125.0, blend_w))
            reg_psi.append(_circ_blend_deg(ps, 130.0, blend_w))
        else:
            # Mild smoothing on loop/turn residues
            prev_ph = phi[i - 1] if i > 0 else ph
            next_ph = phi[i + 1] if i + 1 < len(phi) else ph
            prev_ps = psi[i - 1] if i > 0 else ps
            next_ps = psi[i + 1] if i + 1 < len(psi) else ps
            sm_ph = _circ_blend_deg(ph, 0.5 * (prev_ph + next_ph), 0.15 * blend_w)
            sm_ps = _circ_blend_deg(ps, 0.5 * (prev_ps + next_ps), 0.15 * blend_w)
            reg_phi.append(sm_ph)
            reg_psi.append(sm_ps)

    out = dict(blueprint)
    out["unit_phi_deg"] = [round(v, 3) for v in reg_phi]
    out["unit_psi_deg"] = [round(v, 3) for v in reg_psi]
    out["ss_regularized_blend"] = float(blend_w)
    return out


def _solve_toroid_hinge_closure(n_rep: int, seed: int = 11) -> tuple[list[float], list[float], str] | None:
    """Solve for clash-free closed-ring hinge dihedrals on TM-Toroid-C6 for arbitrary n_rep in [3, 12]."""
    from scipy.optimize import minimize

    target_th = 360.0 / float(max(n_rep, 3))

    def _fast_loss(d: np.ndarray) -> float:
        phi_u, psi_u, _ = motif_torsions("TM-Toroid-C6", hinge_delta=d)
        at2 = build_nerf_polypeptide(phi_u * 2, psi_u * 2)
        u_len = len(phi_u)
        R, t, _ = kabsch_se3(at2["CA"][:u_len], at2["CA"][u_len : 2 * u_len])
        sp = decompose_screw_se3(R, t, at2["CA"][:u_len].mean(axis=0))
        M = np.eye(4, dtype=float)
        M[:3, :3] = R
        M[:3, 3] = t
        M_prev = np.linalg.matrix_power(M, n_rep - 1)
        c_last = M_prev[:3, :3] @ at2["C"][u_len - 1] + M_prev[:3, 3]
        ht = float(np.linalg.norm(c_last - at2["N"][0]))
        M_rep = M @ M_prev
        rot_err = float(np.sum((M_rep[:3, :3] - np.eye(3)) ** 2))
        return (ht - BOND_C_N) ** 2 + 2.0 * rot_err + 0.05 * (abs(sp.theta_deg) - target_th) ** 2 + 2.0 * (sp.tau_a ** 2)

    rng = np.random.default_rng(seed)
    cands = sorted([(_fast_loss(c), c) for c in (rng.uniform(-50.0, 50.0, size=6) for _ in range(20))], key=lambda x: x[0])
    for _, bx in cands[:3]:
        res = minimize(_fast_loss, bx, method="Nelder-Mead", options={"maxiter": 80})
        phi_u, psi_u, ss_u = motif_torsions("TM-Toroid-C6", hinge_delta=res.x)
        at_full = build_nerf_polypeptide(phi_u * n_rep, psi_u * n_rep)
        cl, _ = count_backbone_clashes(at_full, cyclic_macrocycle=True)
        pep = measure_peptide_bond_continuity(at_full, cyclic_macrocycle=True)
        if cl == 0 and pep["chain_breaks_gt_1p65a"] == 0:
            return phi_u, psi_u, ss_u
    return None


def _build_regularized_fallback_blueprint(
    blueprint: Mapping[str, Any],
    target_repeats: int | None = None,
) -> tuple[str, int, dict[str, tuple[float, float]], dict[str, Any]]:
    """Build an idealized fold-faithful Floquet fallback when raw/blended crystal dihedrals clash under ideal NeRF."""
    family = str(blueprint.get("family", "custom_regular")).lower()
    theta = float(blueprint.get("theta_deg", 0.0))
    n_rep = int(target_repeats) if target_repeats is not None else int(blueprint.get("n_repeats", 4))
    source_n_rep = int(blueprint.get("source_n_repeats", n_rep))
    u_len = int(blueprint.get("unit_length", len(blueprint.get("unit_phi_deg", [])) or 33))
    ss_str = str(blueprint.get("secondary_structure") or blueprint.get("secondary_structure_unit") or "")
    frac_e = (ss_str.count("E") / max(len(ss_str), 1)) if ss_str else 0.0
    solved_torsions: tuple[list[float], list[float], str] | None = None

    if family == "toroid":
        arch = "TM-Toroid-C6"
        if n_rep == 6:
            rep_out = 6
        elif 3 <= n_rep <= 12:
            solved_torsions = _solve_toroid_hinge_closure(n_rep)
            rep_out = n_rep if solved_torsions is not None else 6
        else:
            rep_out = 6
        target_th = 360.0 / float(max(rep_out, 3))
        bounds = {"theta_deg": (target_th - 4.0, target_th + 4.0), "tau_a": (0.0, 0.0), "closed_cyclic": (1.0, 1.0)}
        tpl_family = "toroid"
    elif family == "vhh":
        arch = "TM-VHH-IgV"
        bounds = {"theta_deg": (-180.0, 180.0), "tau_a": (0.0, 25.0)}
        rep_out = 1
        tpl_family = "vhh"
    elif family == "beta_solenoid":
        arch = "TM-BetaPrism-Cap24"
        bounds = {"theta_deg": (-18.0, -6.0), "tau_a": (4.6, 5.6)}
        rep_out = max(3, min(n_rep, 6))
        tpl_family = "beta_solenoid"
    elif family in ("darpin", "ankyrin"):
        arch = "DARPin-Ankyrin-33"
        bounds = {"theta_deg": (32.0, 52.0), "tau_a": (6.2, 9.0)}
        rep_out = max(3, min(n_rep, 6))
        tpl_family = family
    elif family == "alpha_solenoid":
        if theta < 0.0:
            arch = "TM-AlphaSol-L28"
            bounds = {"theta_deg": (-35.0, -18.0), "tau_a": (8.5, 12.2)}
        elif u_len >= 36:
            arch = "TM-HeliTriad-39"
            bounds = {"theta_deg": (18.0, 34.0), "tau_a": (9.2, 12.2)}
        else:
            arch = "DARPin-Ankyrin-33"
            bounds = {"theta_deg": (18.0, 52.0), "tau_a": (2.5, 9.0)}
        rep_out = max(3, min(n_rep, 6))
        tpl_family = "alpha_solenoid"
    elif family in ("affibody", "minibinder_3hb"):
        arch = "Affibody-3HB-58"
        bounds = {"theta_deg": (85.0, 115.0), "tau_a": (0.5, 3.2)}
        rep_out = 1
        tpl_family = family
    else:
        # Genuinely unknown custom_regular fold: choose closest secondary-structure-matched template and record provenance
        if frac_e >= 0.35:
            arch = "TM-VHH-IgV"
            bounds = {"theta_deg": (-180.0, 180.0), "tau_a": (0.0, 25.0)}
            rep_out = 1
            tpl_family = "vhh"
        elif n_rep >= 2:
            arch = "TM-HeliTriad-39" if theta >= 0.0 else "TM-AlphaSol-L28"
            bounds = {"theta_deg": (18.0, 34.0), "tau_a": (9.2, 12.2)} if theta >= 0.0 else {"theta_deg": (-35.0, -18.0), "tau_a": (8.5, 12.2)}
            rep_out = max(3, min(n_rep, 6))
            tpl_family = "alpha_solenoid"
        else:
            arch = "Affibody-3HB-58"
            bounds = {"theta_deg": (85.0, 115.0), "tau_a": (0.5, 3.2)}
            rep_out = 1
            tpl_family = "affibody"

    phi_r, psi_r, ss_r = solved_torsions if solved_torsions is not None else motif_torsions(arch)
    if arch == "TM-Toroid-C6":
        fb_handed = "cyclic_closed"
    elif arch in ("TM-AlphaSol-L28", "TM-BetaPrism-Cap24"):
        fb_handed = "left_handed"
    elif arch in ("DARPin-Ankyrin-33", "TM-HeliTriad-39", "Affibody-3HB-58"):
        fb_handed = "right_handed"
    else:
        fb_handed = "left_handed" if theta < 0.0 else "right_handed"

    fb_bp = {
        "entry_id": blueprint.get("entry_id", arch),
        "family": family,
        "source_family": family,
        "regularized_template": arch,
        "template_family": tpl_family,
        "unit_phi_deg": phi_r,
        "unit_psi_deg": psi_r,
        "secondary_structure_unit": ss_r,
        "unit_length": len(phi_r),
        "n_repeats": rep_out,
        "theta_deg": float(blueprint.get("theta_deg", 0.0)),
        "tau_a": float(blueprint.get("tau_a", 0.0)),
        "handedness": fb_handed,
    }
    if rep_out != n_rep:
        fb_bp["source_n_repeats"] = n_rep
    elif blueprint.get("source_n_repeats") is not None:
        fb_bp["source_n_repeats"] = source_n_rep
    return arch, rep_out, bounds, fb_bp


def steer_and_invent_scaffold(
    architecture: str,
    n_repeats: int,
    prior_bounds: dict[str, tuple[float, float]] | None = None,
    seed: int = 11,
    n_particles: int = 24,
    n_steps: int = 8,
    tau_temp: float = 0.35,
    blueprint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Tempered Feynman-Kac SMC on the continuous 6-DOF Floquet turn-dihedral manifold."""
    rng = np.random.default_rng(seed)
    bounds = dict(prior_bounds or {})
    th_lo, th_hi = bounds.get("theta_deg", (-180.0, 180.0))
    tau_lo, tau_hi = bounds.get("tau_a", (0.0, 25.0))
    closed_ring = (
        architecture == "TM-Toroid-C6"
        or (bounds.get("closed_cyclic", (0.0, 0.0))[0] > 0.5)
        or (blueprint is not None and blueprint.get("handedness") == "cyclic_closed")
    )
    span_deg = 2.8 if closed_ring else 9.0

    def eval_state(delta6: np.ndarray) -> tuple[float, int, float, dict[str, np.ndarray], ScrewParameters, str, int, int, dict[str, Any], dict[str, float], dict[str, Any]]:
        atoms, sp, ss, u_len, eff_rep = synthesize_floquet_repeat_chain(
            architecture, n_repeats, hinge_delta=delta6, blueprint=blueprint
        )
        hb = compute_dssp_hbonds(atoms)
        clashes, min_d = count_backbone_clashes(atoms, cyclic_macrocycle=closed_ring)
        cap = compute_cap_shielding(atoms, u_len, eff_rep, cyclic_macrocycle=closed_ring)
        pep = measure_peptide_bond_continuity(atoms, cyclic_macrocycle=closed_ring)

        # Window adherence potential + physical H-bond & packing reward
        win_pen = 0.0
        if sp.theta_deg < th_lo:
            win_pen += 0.12 * (th_lo - sp.theta_deg) ** 2
        elif sp.theta_deg > th_hi:
            win_pen += 0.12 * (sp.theta_deg - th_hi) ** 2
        if not closed_ring:
            if sp.tau_a < tau_lo:
                win_pen += 0.25 * (tau_lo - sp.tau_a) ** 2
            elif sp.tau_a > tau_hi:
                win_pen += 0.25 * (sp.tau_a - tau_hi) ** 2
        else:
            # Macrocyclic ring closure potential on (theta = 360/N deg, tau = 0 A, C_end-N_0 = 1.329 A)
            target_theta = 360.0 / float(max(eff_rep, 3))
            win_pen += 1.5 * (abs(sp.theta_deg) - target_theta) ** 2 + 4.0 * (sp.tau_a ** 2) + 2.5 * (pep["head_to_tail_cn_a"] - BOND_C_N) ** 2

        clash_pen = 3.2 * clashes + 2.2 * max(0.0, 2.55 - min_d)
        reward = (
            -hb["mean_energy_per_res_kcal"] * 2.4
            + 0.09 * hb["inter_unit_hbonds"]
            + 1.8 * cap["capped_hydrophilic_shield_score"]
            - win_pen
            - clash_pen
        )
        return reward, clashes, min_d, atoms, sp, ss, u_len, eff_rep, hb, cap, pep

    # Initialize particle cloud across wide dihedral dispersion (including basin anchor at particle 0..1)
    particles = rng.uniform(-span_deg, span_deg, size=(n_particles, 6))
    if blueprint is not None:
        particles[0] = np.zeros(6, dtype=float)
        if n_particles >= 2:
            particles[1] = rng.normal(0.0, 0.35, size=6)
    else:
        particles[0] = rng.normal(0.0, 0.35, size=6)
    if blueprint is not None:
        _, cl0, _, _, _, _, _, _, _, _, pep0 = eval_state(np.zeros(6, dtype=float))
        brk0 = pep0["chain_breaks_gt_1p65a"]
        if (cl0 > 0 or brk0 > 0) and not blueprint.get("regularized_template"):
            # Attempt SS-conditioned dihedral regularization on corpus blueprint itself before falling back
            best_reg = (cl0 + 100 * brk0, blueprint)
            for bw in (0.25, 0.5, 0.75, 1.0):
                cand_bp = _ss_regularize_blueprint(blueprint, bw)
                at_b, _, _, _, _ = synthesize_floquet_repeat_chain(architecture, n_repeats, blueprint=cand_bp)
                cl_b, _ = count_backbone_clashes(at_b, cyclic_macrocycle=closed_ring)
                pep_b = measure_peptide_bond_continuity(at_b, cyclic_macrocycle=closed_ring)
                score_b = cl_b + 100 * pep_b["chain_breaks_gt_1p65a"]
                if score_b < best_reg[0]:
                    best_reg = (score_b, cand_bp)
                if score_b == 0:
                    break
            if best_reg[0] < (cl0 + 100 * brk0) and best_reg[0] <= 20:
                blueprint = best_reg[1]
                _, cl0, _, _, _, _, _, _, _, _, pep0 = eval_state(np.zeros(6, dtype=float))
                brk0 = pep0["chain_breaks_gt_1p65a"]

        if cl0 > 20:
            fb_arch, fb_rep, fb_bounds, fb_bp = _build_regularized_fallback_blueprint(blueprint, target_repeats=n_repeats)
            fb_res = steer_and_invent_scaffold(
                fb_arch,
                fb_rep,
                prior_bounds=fb_bounds,
                seed=seed,
                n_particles=n_particles,
                n_steps=n_steps,
                tau_temp=tau_temp,
                blueprint=fb_bp,
            )
            fb_res["summary"]["requested_alias"] = architecture
            fb_res["summary"]["regularized_from_corpus"] = True
            fb_res["summary"]["regularized_template"] = fb_arch
            fb_res["summary"]["source_family"] = fb_bp.get("source_family", fb_bp.get("family"))
            if fb_bp.get("template_family"):
                fb_res["summary"]["template_family"] = fb_bp["template_family"]
            if fb_bp.get("source_n_repeats") is not None:
                fb_res["summary"]["source_n_repeats"] = int(fb_bp["source_n_repeats"])
            return fb_res
    log_weights = np.zeros(n_particles, dtype=float)
    betas = np.linspace(0.15, 1.0, n_steps) / max(tau_temp, 1e-6)
    trajectory: list[dict[str, float]] = []

    best_key = (10**9, -1e9)  # (clashes + 100*chain_breaks asc, -reward asc) -> strictly prefers 0 breaks & 0 clashes
    best_atoms: dict[str, np.ndarray] | None = None
    best_metrics: dict[str, Any] = {}

    def _pack_metrics(rw: float, cl: int, md: float, at: dict[str, np.ndarray], sp: ScrewParameters, ss: str, u_len: int, eff_rep: int, hb: dict[str, Any], cp_s: dict[str, float], pep: dict[str, Any]) -> dict[str, Any]:
        cyc = verify_screw_cycle_consistency(at, u_len, eff_rep, sp.theta_deg, sp.tau_a)
        packed = {
            "architecture": "Affibody-3HB-58" if architecture == "Affibody-3HB-57" else architecture,
            "requested_alias": architecture,
            "n_repeats": eff_rep,
            "unit_length": u_len,
            "total_residues": len(at["CA"]),
            "secondary_structure_unit": ss,
            "theta_deg": sp.theta_deg,
            "tau_a": sp.tau_a,
            "pitch_a": sp.pitch_a,
            "superhelix_radius_a": sp.superhelix_radius_a,
            "curvature_inv_a": sp.curvature_inv_a,
            "handedness": "cyclic_closed" if closed_ring else sp.handedness,
            "reward_score": round(rw, 4),
            "clashes_under_2p35a": cl,
            "min_nonbonded_dist_a": md,
            "covalent_continuity": pep,
            "max_peptide_bond_err_a": pep["max_cn_bond_err_a"],
            "hbonds": hb,
            "cap_shielding": cp_s,
            "cycle_consistency": cyc,
        }
        if blueprint is not None and blueprint.get("ss_regularized_blend"):
            packed["ss_regularized_blend"] = blueprint["ss_regularized_blend"]
        if blueprint is not None and blueprint.get("source_family"):
            packed["source_family"] = blueprint["source_family"]
        if blueprint is not None and blueprint.get("regularized_template"):
            packed["regularized_template"] = blueprint["regularized_template"]
        if blueprint is not None and blueprint.get("template_family"):
            packed["template_family"] = blueprint["template_family"]
        if blueprint is not None and blueprint.get("source_n_repeats") is not None:
            packed["source_n_repeats"] = int(blueprint["source_n_repeats"])
        return packed

    rewards = np.zeros(n_particles, dtype=float)
    step_clashes = [0] * n_particles
    step_hb = [0.0] * n_particles
    for idx in range(n_particles):
        rw, cl, md, at, sp, ss, u_len, eff_rep, hb, cp_s, pep = eval_state(particles[idx])
        rewards[idx] = rw
        step_clashes[idx] = cl
        step_hb[idx] = hb["mean_energy_per_res_kcal"]
        cand_key = (cl + 100 * pep["chain_breaks_gt_1p65a"], -rw)
        if cand_key < best_key:
            best_key = cand_key
            best_atoms = at
            best_metrics = _pack_metrics(rw, cl, md, at, sp, ss, u_len, eff_rep, hb, cp_s, pep)

    for step in range(n_steps):
        beta_cur = float(betas[step])
        beta_prev = 0.0 if step == 0 else float(betas[step - 1])
        inc = (beta_cur - beta_prev) * rewards
        log_weights = log_weights + inc
        log_weights = log_weights - float(np.max(log_weights))
        w = np.exp(log_weights)
        w = w / float(np.sum(w))
        ess = 1.0 / float(np.sum(w * w))

        resampled = False
        if ess <= 0.5 * n_particles and step < n_steps - 1:
            positions = (rng.random() + np.arange(n_particles)) / n_particles
            cumsum = np.cumsum(w)
            cumsum[-1] = 1.0
            indices = np.searchsorted(cumsum, positions)
            particles = particles[indices].copy()
            rewards = rewards[indices].copy()
            step_clashes = [step_clashes[int(k)] for k in indices]
            step_hb = [step_hb[int(k)] for k in indices]
            log_weights = np.zeros(n_particles, dtype=float)
            resampled = True

        mh_accepts = 0
        if step < n_steps - 1:
            step_sigma = (0.68 ** step) * (0.65 if closed_ring else 2.2)
            for idx in range(n_particles):
                prop = np.clip(particles[idx] + rng.normal(0.0, step_sigma, size=6), -span_deg, span_deg)
                rw_p, cl_p, md_p, at_p, sp_p, ss_p, ul_p, er_p, hb_p, cp_p, pep_p = eval_state(prop)
                log_acc = min(0.0, beta_cur * (rw_p - float(rewards[idx])))
                if math.log(max(rng.random(), 1e-15)) <= log_acc:
                    particles[idx] = prop
                    rewards[idx] = rw_p
                    step_clashes[idx] = cl_p
                    step_hb[idx] = hb_p["mean_energy_per_res_kcal"]
                    mh_accepts += 1
                    cand_key = (cl_p + 100 * pep_p["chain_breaks_gt_1p65a"], -rw_p)
                    if cand_key < best_key:
                        best_key = cand_key
                        best_atoms = at_p
                        best_metrics = _pack_metrics(rw_p, cl_p, md_p, at_p, sp_p, ss_p, ul_p, er_p, hb_p, cp_p, pep_p)

        trajectory.append(
            {
                "step": step,
                "beta": round(beta_cur, 4),
                "mean_reward": round(float(np.mean(rewards)), 4),
                "max_reward": round(float(np.max(rewards)), 4),
                "mean_hbond_per_res_kcal": round(float(np.mean(step_hb)), 4),
                "zero_clash_fraction": round(float(np.mean([c == 0 for c in step_clashes])), 4),
                "ess": round(ess, 3),
                "mh_accept_rate": round(mh_accepts / n_particles, 4) if step < n_steps - 1 else 0.0,
                "resampled": resampled,
            }
        )

    assert best_atoms is not None
    best_breaks = int(best_metrics.get("covalent_continuity", {}).get("chain_breaks_gt_1p65a", 0))
    if blueprint is not None and (best_metrics.get("clashes_under_2p35a", 0) > 0 or best_breaks > 0) and (
        not blueprint.get("regularized_template")
        or (blueprint.get("regularized_template") == "TM-Toroid-C6" and int(n_repeats) != 6)
    ):
        fb_target = 6 if blueprint.get("regularized_template") == "TM-Toroid-C6" else n_repeats
        fb_arch, fb_rep, fb_bounds, fb_bp = _build_regularized_fallback_blueprint(blueprint, target_repeats=fb_target)
        fb_res = steer_and_invent_scaffold(
            fb_arch,
            fb_rep,
            prior_bounds=fb_bounds,
            seed=seed,
            n_particles=n_particles,
            n_steps=n_steps,
            tau_temp=tau_temp,
            blueprint=fb_bp,
        )
        fb_res["summary"]["requested_alias"] = architecture
        fb_res["summary"]["regularized_from_corpus"] = True
        fb_res["summary"]["regularized_template"] = fb_arch
        fb_res["summary"]["source_family"] = fb_bp.get("source_family", fb_bp.get("family"))
        if fb_bp.get("template_family"):
            fb_res["summary"]["template_family"] = fb_bp["template_family"]
        if fb_bp.get("source_n_repeats") is not None:
            fb_res["summary"]["source_n_repeats"] = int(fb_bp["source_n_repeats"])
        return fb_res
    return {"summary": best_metrics, "trajectory": trajectory, "atoms": best_atoms}


def invent_joint_scaffold_from_blueprint(
    blueprint: Mapping[str, Any],
    n_repeats: int | None = None,
    prior_bounds: dict[str, tuple[float, float]] | None = None,
    seed: int = 11,
    n_particles: int = 24,
    n_steps: int = 8,
) -> "JointScaffold":
    """Invent, assign roles, repair liabilities, and validate a JointScaffold from a corpus blueprint."""
    import joint_scaffold as js_mod
    import scaffold_grammar as sg_mod

    family = str(blueprint.get("family") or "custom_regular").lower()
    arch_name = str(blueprint.get("entry_id") or blueprint.get("architecture") or family or "corpus_scaffold")
    bp_rep = int(blueprint.get("n_repeats", 4))
    is_cyclic_bp = family == "toroid" or str(blueprint.get("handedness", "")).lower() == "cyclic_closed"
    if n_repeats is not None:
        eff_rep = int(n_repeats)
    else:
        if is_cyclic_bp and bp_rep >= 3:
            eff_rep = max(3, min(bp_rep, 12))
        else:
            eff_rep = 1 if bp_rep == 1 else max(2, min(bp_rep, 6))

    bp_run = dict(blueprint)
    if eff_rep != bp_rep:
        bp_run["source_n_repeats"] = bp_rep
        bp_run["n_repeats"] = eff_rep

    bounds = dict(prior_bounds or {})
    if not bounds and "theta_deg" in blueprint and "tau_a" in blueprint:
        th = float(blueprint["theta_deg"])
        ta = float(blueprint["tau_a"])
        if is_cyclic_bp and abs(ta) < 0.8 and eff_rep >= 3:
            target_th = 360.0 / float(max(eff_rep, 3))
            bounds = {"theta_deg": (target_th - 10.0, target_th + 10.0), "tau_a": (-0.5, 0.5), "closed_cyclic": (1.0, 1.0)}
        else:
            bounds = {"theta_deg": (th - 12.0, th + 12.0), "tau_a": (max(0.0, ta - 2.5), ta + 2.5)}

    inv = steer_and_invent_scaffold(
        arch_name,
        eff_rep,
        prior_bounds=bounds,
        seed=seed,
        n_particles=n_particles,
        n_steps=n_steps,
        blueprint=bp_run,
    )
    s = inv["summary"]
    fam_for_roles = "solenoid" if family in ("alpha_solenoid", "beta_solenoid", "ankyrin", "custom_regular") else family
    is_cyclic = bool(s.get("handedness") == "cyclic_closed")
    allow_ss = bool(family in ("vhh", "toroid", "beta_solenoid") or is_cyclic)

    roles = sg_mod.assign_3d_structural_roles(
        inv["atoms"],
        s["unit_length"],
        s["n_repeats"],
        s["secondary_structure_unit"],
        scaffold_family=fam_for_roles,
        allow_disulfides=allow_ss,
    )
    open_ended = (not is_cyclic) and (int(s["n_repeats"]) >= 2 or "cap" in roles)
    champ_seq = ""
    for trial in range(8):
        seq_res = sg_mod.sample_sequences_for_roles(
            roles,
            s["unit_length"],
            mode="hard_grammar",
            n_samples=16,
            seed=seed + 101 * trial,
        )
        repaired = sg_mod.repair_sequence_confluent(seq_res["champion_sequence"], roles)
        cand_seq = repaired["repaired_seq"]
        if not open_ended:
            champ_seq = cand_seq
            break
        sap_cand = sg_mod.compute_spatial_aggregation_propensity(inv["atoms"], cand_seq)
        champ_seq = cand_seq
        if sap_cand["terminal_sap"] < 0.0:
            break
    if open_ended and sg_mod.compute_spatial_aggregation_propensity(inv["atoms"], champ_seq)["terminal_sap"] >= 0.0:
        # Polarize terminal cap/rim positions in the N/C cap windows if statistical sampling stayed slightly positive
        n_res_c = len(champ_seq)
        cap_k = min(20, max(4, n_res_c // 6))
        term_indices = list(range(cap_k)) + list(range(max(cap_k, n_res_c - cap_k), n_res_c))
        chars = list(champ_seq)
        polar_cycle = "EQKDRN"
        p_i = 0
        for idx_t in term_indices:
            if roles[idx_t] in ("cap", "rim") and sg_mod.KD_HYDROPATHY.get(chars[idx_t], 0.0) > -1.0:
                chars[idx_t] = polar_cycle[p_i % len(polar_cycle)]
                p_i += 1
        champ_seq = sg_mod.repair_sequence_confluent("".join(chars), roles)["repaired_seq"]
    logits = sg_mod.build_role_aa_logits(roles, s["unit_length"], mode="hard_grammar", seed=seed)

    jsc = js_mod.JointScaffold.from_backbone_dict(
        scaffold_id=f"{arch_name}-seed{seed}",
        family=family,
        source_corpus_pdb=str(blueprint.get("source", arch_name)),
        screw_params=s,
        atoms_dict=inv["atoms"],
        roles=roles,
        sequence=champ_seq,
        aa_logits=logits,
        cyclic_macrocycle=is_cyclic,
        secondary_structure=str(s["secondary_structure_unit"]) * int(s["n_repeats"]),
    )
    vc = js_mod.validate_consistency(jsc)
    if not vc["ok"]:
        raise ValueError(f"Invented JointScaffold failed validate_consistency: {vc['failures']}")
    return jsc


def write_backbone_pdb(
    out_path: Path,
    atoms: dict[str, np.ndarray],
    sequence: str,
    title: str,
    chain_id: str = "A",
    cyclic_macrocycle: bool = False,
) -> None:
    """Write standard multi-atom PDB coordinates (`N, CA, C, O, CB`) with optional macrocyclic `LINK` record."""
    one_to_three = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_res = len(atoms["CA"])
    if len(sequence) != n_res:
        raise ValueError(f"Sequence length {len(sequence)} != coordinate length {n_res}")
    lines = [f"HEADER    DE NOVO REGULAR PROTEIN                 30-NOV-26   TECT", f"TITLE     {title[:70]}"]
    if cyclic_macrocycle:
        r_first = one_to_three.get(sequence[0], "ALA")
        r_last = one_to_three.get(sequence[-1], "ALA")
        d_ht = float(np.linalg.norm(atoms["C"][-1] - atoms["N"][0]))
        lines.append(
            f"LINK         C   {r_last:>3s} {chain_id:1s}{n_res:4d}                 "
            f"N   {r_first:>3s} {chain_id:1s}   1     1555   1555  {d_ht:5.2f}"
        )
    serial = 1
    for i in range(n_res):
        aa = sequence[i]
        res3 = one_to_three.get(aa, "ALA")
        atom_order = ("N", "CA", "C", "O") if aa == "G" else ("N", "CA", "C", "O", "CB")
        for aname in atom_order:
            x, y, z = [float(v) for v in atoms[aname][i]]
            elem = aname[0]
            lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} {res3:>3s} {chain_id:1s}{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           {elem:>2s}"
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_pdb_repeat_screw_profile(
    ca_xyz: np.ndarray,
    repeat_len: int,
    start_offset: int = 0,
    n_windows: int = 6,
    c_xyz: Sequence[Sequence[float] | None] | None = None,
    n_xyz: Sequence[Sequence[float] | None] | None = None,
    resnums: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Extract empirical Chasles screw invariants, 10 A burial density, and C-N error across crystal repeats."""
    coords = np.asarray(ca_xyz, dtype=float)
    thetas: list[float] = []
    taus: list[float] = []
    radii: list[float] = []
    rmsds: list[float] = []
    ref_axis: np.ndarray | None = None

    for w in range(n_windows):
        i0 = start_offset + w * repeat_len
        i1 = i0 + repeat_len
        i2 = i1 + repeat_len
        if i2 > len(coords):
            break
        seg_a = coords[i0:i1]
        seg_b = coords[i1:i2]
        R, t, rmsd = kabsch_se3(seg_a, seg_b)
        sp = decompose_screw_se3(R, t, seg_a.mean(axis=0), reference_axis=ref_axis)
        if ref_axis is None:
            ref_axis = np.array(sp.axis_unit, dtype=float)
        thetas.append(sp.theta_deg)
        taus.append(sp.tau_a)
        radii.append(sp.superhelix_radius_a)
        rmsds.append(rmsd)

    if not thetas:
        raise ValueError("Insufficient coordinates for repeat screw extraction")

    # Measure empirical 10 A CA coordination density on internal span
    span_end = min(len(coords), start_offset + (len(thetas) + 1) * repeat_len)
    span = coords[start_offset:span_end]
    dmat = np.sqrt(np.sum((span[:, None, :] - span[None, :, :]) ** 2, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    nb_10 = np.sum(dmat < 10.0, axis=1).astype(float)
    core_nb = float(np.quantile(nb_10, 0.55))

    # Measure empirical crystal C_i - N_{i+1} peptide bond deviation when main-chain C/N atoms are available
    max_cn_err = 0.032
    if c_xyz is not None and n_xyz is not None and len(c_xyz) == len(coords) and len(n_xyz) == len(coords):
        cn_errs: list[float] = []
        for idx in range(start_offset, max(start_offset, span_end - 1)):
            c_i = c_xyz[idx]
            n_next = n_xyz[idx + 1]
            if c_i is None or n_next is None:
                continue
            if resnums is not None and (int(resnums[idx + 1]) - int(resnums[idx])) != 1:
                continue
            d_cn = float(np.linalg.norm(np.asarray(c_i, dtype=float) - np.asarray(n_next, dtype=float)))
            if d_cn <= 1.65:
                cn_errs.append(abs(d_cn - BOND_C_N))
        if cn_errs:
            max_cn_err = float(np.max(cn_errs))

    mean_th = float(np.mean(thetas))
    mean_tau = float(np.mean(taus))
    n_st = len(thetas)
    return {
        "n_steps_measured": n_st,
        "repeat_len": repeat_len,
        "theta_mean_deg": round(mean_th, 3),
        "theta_sd_deg": round(float(np.std(thetas)), 3),
        "theta_se_deg": round(float(np.std(thetas, ddof=1) / math.sqrt(n_st)) if n_st > 1 else 0.0, 3),
        "tau_mean_a": round(mean_tau, 3),
        "tau_sd_a": round(float(np.std(taus)), 3),
        "tau_se_a": round(float(np.std(taus, ddof=1) / math.sqrt(n_st)) if n_st > 1 else 0.0, 3),
        "superhelix_radius_mean_a": round(float(np.mean(radii)), 3),
        "inter_repeat_rmsd_mean_a": round(float(np.mean(rmsds)), 3),
        "core_mean_neighbors_10a": round(core_nb, 3),
        "max_cn_bond_err_a": round(max_cn_err, 4),
        "handedness": "cyclic_closed" if abs(mean_tau) < 0.8 else ("right_handed" if mean_th >= 0 else "left_handed"),
    }


def run_selftest() -> int:
    # 1. Reject improper E(3) reflection
    refl = np.diag([1.0, 1.0, -1.0])
    ok, _, det = validate_so3(refl)
    assert not ok and det < 0.0, "Failed to reject mirror reflection"

    # 2. Exact left- vs right-handed Floquet-Chasles continuous screw recovery + 0 chain breaks
    for arch, expected_hand in (("TM-AlphaSol-L28", "left_handed"), ("DARPin-Ankyrin-33", "right_handed")):
        atoms, sp, _, u_len, eff_r = synthesize_floquet_repeat_chain(arch, 4)
        pep = measure_peptide_bond_continuity(atoms)
        cl, _ = count_backbone_clashes(atoms)
        cyc = verify_screw_cycle_consistency(atoms, u_len, eff_r, sp.theta_deg, sp.tau_a)
        assert pep["chain_breaks_gt_1p65a"] == 0 and pep["max_cn_bond_err_a"] < 1e-4, f"Broken peptide bond: {pep}"
        assert cl == 0, f"Unexpected clashes in {arch}: {cl}"
        assert sp.handedness == expected_hand, f"Handedness mismatch: {sp.handedness} vs {expected_hand}"
        assert cyc["theta_abs_err_deg"] < 1e-4 and cyc["tau_abs_err_a"] < 1e-4, f"Cycle error: {cyc}"

    # 3. Verify SMC inventor produces zero-clash, unbroken left-handed beta-prism with inter-rung beta H-bonds
    inv = steer_and_invent_scaffold(
        "TM-BetaPrism-Cap24",
        n_repeats=5,
        prior_bounds={"theta_deg": (-20.0, -6.0), "tau_a": (4.5, 5.6)},
        seed=17,
        n_particles=16,
        n_steps=6,
    )
    s = inv["summary"]
    assert s["handedness"] == "left_handed", f"Expected left-handed prism, got {s}"
    assert s["clashes_under_2p35a"] == 0, f"Unexpected steric clashes: {s}"
    assert s["covalent_continuity"]["chain_breaks_gt_1p65a"] == 0, f"Chain break in invented prism: {s}"
    assert s["hbonds"]["inter_unit_hbonds"] >= 15, f"Missing parallel beta-ladder H-bonds: {s}"
    assert s["cycle_consistency"]["theta_abs_err_deg"] < 1e-4
    print(
        json.dumps(
            {
                "module": "screw_manifold",
                "ok": True,
                "sample_invented": s["architecture"],
                "theta_deg": s["theta_deg"],
                "tau_a": s["tau_a"],
                "hbonds": s["hbonds"]["hbond_count"],
                "inter_unit_hbonds": s["hbonds"]["inter_unit_hbonds"],
                "clashes": s["clashes_under_2p35a"],
                "max_cn_err_a": s["max_peptide_bond_err_a"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
