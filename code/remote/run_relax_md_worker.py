#!/usr/bin/env python3
"""Remote OpenMM Amber14 restrained relaxation & GROMACS explicit-solvent MD worker.

Enforces `mmpbsa_ranking = False`, `10.0 kcal/mol/A^2` heavy-atom restraints in
`pdbfixer` + `OpenMM`, strict `.ndx` group atom-count guards (`resolve_groups_by_name`),
and `GROMACS` explicit-solvent production (`300 K` / `310 K` -> `.xvg` + summary).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

HEADER_RE = re.compile(r"^\[\s*([^\]]+?)\s*\]$")


def enforce_no_mmpbsa(mmpbsa_ranking: bool) -> None:
    """Strictly forbid MM/PBSA enthalpy ranking per pipeline policy."""
    if bool(mmpbsa_ranking):
        raise ValueError("mmpbsa_ranking must remain False; single-trajectory enthalpy totals cannot rank designs.")


def sanitize_pdb_text(raw: str) -> str:
    """Strip premature END/HEADER cards from concatenated multi-chain PDBs while preserving chains."""
    out: list[str] = []
    last_chain: str | None = None
    for line in raw.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            ch = line[21:22]
            if last_chain is not None and ch != last_chain and (not out or not out[-1].startswith("TER")):
                out.append("TER")
            out.append(line)
            last_chain = ch
        elif line.startswith("TER") and out and not out[-1].startswith("TER"):
            out.append(line)
    if out and not out[-1].startswith("TER"):
        out.append("TER")
    out.append("END")
    return "\n".join(out) + "\n"


def parse_ndx(ndx_path: Path) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    current: str | None = None
    for raw in ndx_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = HEADER_RE.match(line)
        if m:
            current = m.group(1)
            groups.setdefault(current, [])
        elif current is not None:
            groups[current].extend(int(tok) for tok in line.split())
    return groups


def count_pdb_atoms_by_group_key(pdb_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        ch = line[21].strip()
        seg = line[72:76].strip()
        if ch:
            counts[ch] = counts.get(ch, 0) + 1
        if seg and seg != ch:
            counts[seg] = counts.get(seg, 0) + 1
    return counts


def resolve_groups_by_name(
    ndx_path: Path,
    pdb_path: Path,
    receptor_name: str,
    ligand_name: str,
    receptor_chain: str | None = None,
    ligand_chain: str | None = None,
) -> dict[str, Any]:
    """Resolve GROMACS receptor/ligand groups by name and verify PDB atom counts."""
    groups = parse_ndx(ndx_path)
    counts = count_pdb_atoms_by_group_key(pdb_path)
    order = list(groups.keys())
    if receptor_name not in groups:
        raise ValueError(f"Receptor group {receptor_name!r} missing from {ndx_path}; available: {order}")
    if ligand_name not in groups:
        raise ValueError(f"Ligand group {ligand_name!r} missing from {ndx_path}; available: {order}")

    rec_n = len(groups[receptor_name])
    lig_n = len(groups[ligand_name])
    rec_key = receptor_chain or receptor_name
    lig_key = ligand_chain or ligand_name
    if rec_key not in counts:
        raise ValueError(f"Receptor chain/segid {rec_key!r} not found in {pdb_path}")
    if lig_key not in counts:
        raise ValueError(f"Ligand chain/segid {lig_key!r} not found in {pdb_path}")
    if rec_n != counts[rec_key]:
        raise ValueError(f"Receptor atom count mismatch for {receptor_name}: ndx={rec_n} vs pdb[{rec_key}]={counts[rec_key]}")
    if lig_n != counts[lig_key]:
        raise ValueError(f"Ligand atom count mismatch for {ligand_name}: ndx={lig_n} vs pdb[{lig_key}]={counts[lig_key]}")
    return {
        "receptor": {"name": receptor_name, "ndx_index": order.index(receptor_name), "atoms": rec_n},
        "ligand": {"name": ligand_name, "ndx_index": order.index(ligand_name), "atoms": lig_n},
    }


def parse_xvg(xvg_path: Path) -> np.ndarray:
    rows = []
    for raw in xvg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "@")):
            continue
        cols = line.split()
        if len(cols) >= 2:
            try:
                rows.append((float(cols[0]), float(cols[1])))
            except ValueError:
                continue
    return np.asarray(rows, dtype=float)


def relax_with_openmm(
    in_pdb: Path,
    out_pdb: Path,
    restraint_kcal: float = 10.0,
    max_iterations: int = 500,
    ph: float = 7.4,
) -> dict[str, Any]:
    """Fix missing atoms/hydrogens via PDBFixer and minimize with OpenMM Amber14 restraints."""
    import openmm
    from openmm import app, unit
    from pdbfixer import PDBFixer

    clean = sanitize_pdb_text(in_pdb.read_text(encoding="utf-8", errors="replace"))
    fixer = PDBFixer(pdbfile=io.StringIO(clean))
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)

    try:
        ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    except Exception:
        ff = app.ForceField("amber14-all.xml")

    system = ff.createSystem(
        fixer.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer,
        constraints=app.HBonds,
    )
    if restraint_kcal > 0:
        k_kj_nm2 = restraint_kcal * 418.4
        rest = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        rest.addGlobalParameter("k", k_kj_nm2)
        rest.addPerParticleParameter("x0")
        rest.addPerParticleParameter("y0")
        rest.addPerParticleParameter("z0")
        for atom in fixer.topology.atoms():
            if atom.element is not None and atom.element.symbol != "H":
                pos = fixer.positions[atom.index].value_in_unit(unit.nanometer)
                rest.addParticle(atom.index, [pos[0], pos[1], pos[2]])
        system.addForce(rest)

    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    try:
        platform = openmm.Platform.getPlatformByName("CUDA")
    except Exception:
        platform = openmm.Platform.getPlatformByName("CPU")
    context = openmm.Context(system, integrator, platform)
    context.setPositions(fixer.positions)
    e_before = float(context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    openmm.LocalEnergyMinimizer.minimize(
        context,
        tolerance=10.0 * unit.kilojoules_per_mole / unit.nanometer,
        maxIterations=max_iterations,
    )
    st = context.getState(getPositions=True, getEnergy=True)
    e_after = float(st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_pdb.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(fixer.topology, st.getPositions(), fh, keepIds=True)
    return {"energy_before_kj": round(e_before, 2), "energy_after_kj": round(e_after, 2), "atoms": fixer.topology.getNumAtoms()}


def write_mdp_templates(out_dir: Path, temps_k: list[int], md_ns: float, seed: int) -> dict[int, dict[str, Path]]:
    """Write deterministic EM, NVT, NPT, and production MD .mdp files."""
    nsteps = max(5000, int(round((md_ns * 1000.0) / 0.002)))
    mdp_dir = out_dir / "mdp"
    mdp_dir.mkdir(parents=True, exist_ok=True)
    em_mdp = mdp_dir / "em.mdp"
    em_mdp.write_text(
        "integrator = steep\nemtol = 1000.0\nemstep = 0.01\nnsteps = 5000\n"
        "cutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\npbc = xyz\n",
        encoding="utf-8",
    )
    out: dict[int, dict[str, Path]] = {}
    for temp in temps_k:
        nvt = mdp_dir / f"nvt_{temp}K.mdp"
        nvt.write_text(
            f"integrator = md\ndt = 0.002\nnsteps = 10000\ngen_vel = yes\ngen_temp = {temp}\ngen_seed = {seed}\n"
            f"tcoupl = V-rescale\ntc-grps = Protein Non-Protein\ntau_t = 0.1 0.1\nref_t = {temp} {temp}\n"
            "pcoupl = no\nconstraints = h-bonds\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n",
            encoding="utf-8",
        )
        npt = mdp_dir / f"npt_{temp}K.mdp"
        npt.write_text(
            f"integrator = md\ndt = 0.002\nnsteps = 10000\n"
            f"tcoupl = V-rescale\ntc-grps = Protein Non-Protein\ntau_t = 0.1 0.1\nref_t = {temp} {temp}\n"
            "pcoupl = C-rescale\nref_p = 1.0\ncompressibility = 4.5e-5\n"
            "constraints = h-bonds\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n",
            encoding="utf-8",
        )
        md = mdp_dir / f"md_{temp}K.mdp"
        md.write_text(
            f"; Tectomor explicit-solvent MD ({temp} K, mmpbsa_ranking=false)\n"
            f"integrator = md\ndt = 0.002\nnsteps = {nsteps}\nnstxout-compressed = 5000\n"
            f"tcoupl = V-rescale\ntc-grps = Protein Non-Protein\ntau_t = 0.1 0.1\nref_t = {temp} {temp}\n"
            "pcoupl = C-rescale\nref_p = 1.0\ncompressibility = 4.5e-5\n"
            f"gen_vel = no\nconstraints = h-bonds\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n",
            encoding="utf-8",
        )
        out[temp] = {"em": em_mdp, "nvt": nvt, "npt": npt, "md": md}
    return out


def _ordered_pdb_chains(pdb_path: Path) -> list[str]:
    chains: list[str] = []
    seen: set[str] = set()
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        ch = line[21].strip()
        if ch and ch not in seen:
            seen.add(ch)
            chains.append(ch)
    return chains


def _chain_atom_ranges(pdb_path: Path) -> dict[str, list[tuple[int, int]]]:
    """Return 1-based contiguous atom-index ranges per chain ID matching GROMACS proc.pdb/md.tpr order."""
    spans: dict[str, list[tuple[int, int]]] = {}
    atom_idx = 0
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        atom_idx += 1
        ch = line[21].strip()
        if not ch:
            continue
        ch_spans = spans.setdefault(ch, [])
        if ch_spans and ch_spans[-1][1] == atom_idx - 1:
            ch_spans[-1] = (ch_spans[-1][0], atom_idx)
        else:
            ch_spans.append((atom_idx, atom_idx))
    return spans


def _build_make_ndx_commands(
    proc_pdb: Path,
    base_group_count: int,
    binder_ch: str,
    target_chains: list[str],
) -> tuple[list[str], str, str]:
    """Build gmx make_ndx commands using 1-based atom ranges so .gro chain-ID stripping cannot empty groups."""
    ranges = _chain_atom_ranges(proc_pdb)
    next_idx = int(base_group_count)
    cmds: list[str] = []

    def _range_expr(ch: str) -> str:
        ch_spans = ranges.get(ch, [])
        if not ch_spans:
            raise ValueError(f"Chain {ch!r} has no atoms in {proc_pdb}")
        return " | ".join(f"a {s}-{e}" for s, e in ch_spans)

    lig_group = f"Binder_{binder_ch}"
    cmds.append(_range_expr(binder_ch))
    cmds.append(f"name {next_idx} {lig_group}")
    next_idx += 1

    target_idxs: list[int] = []
    for t_ch in target_chains:
        cmds.append(_range_expr(t_ch))
        cmds.append(f"name {next_idx} Target_{t_ch}")
        target_idxs.append(next_idx)
        next_idx += 1

    if len(target_chains) > 1:
        cmds.append(" | ".join(str(i) for i in target_idxs))
        cmds.append(f"name {next_idx} Target_All")
        rec_group = "Target_All"
    else:
        rec_group = f"Target_{target_chains[0]}"
    cmds.append("q")
    return cmds, rec_group, lig_group


def run_gromacs_pipeline(
    relaxed_pdb: Path,
    work_dir: Path,
    temp_k: int,
    mdps: dict[str, Path],
) -> dict[str, Any]:
    """Execute explicit-solvent GROMACS pipeline and extract RMSF/RMS/Rg/H-bond XVGs."""
    work_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gmx", "pdb2gmx", "-f", str(relaxed_pdb), "-o", "proc.pdb", "-water", "tip3p", "-ff", "amber99sb-ildn", "-ignh"], cwd=work_dir, check=True)
    subprocess.run(["gmx", "editconf", "-f", "proc.pdb", "-o", "box.gro", "-c", "-d", "1.0", "-bt", "dodecahedron"], cwd=work_dir, check=True)
    subprocess.run(["gmx", "solvate", "-cp", "box.gro", "-cs", "spc216.gro", "-o", "solv.gro", "-p", "topol.top"], cwd=work_dir, check=True)
    subprocess.run(["gmx", "grompp", "-f", str(mdps["em"]), "-c", "solv.gro", "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "2"], cwd=work_dir, check=True)
    subprocess.run(["gmx", "genion", "-s", "ions.tpr", "-o", "ions.gro", "-p", "topol.top", "-pname", "NA", "-nname", "CL", "-neutral", "-conc", "0.15"], cwd=work_dir, input="SOL\n", text=True, check=True)
    subprocess.run(["gmx", "grompp", "-f", str(mdps["em"]), "-c", "ions.gro", "-p", "topol.top", "-o", "em.tpr", "-maxwarn", "2"], cwd=work_dir, check=True)
    subprocess.run(["gmx", "mdrun", "-deffnm", "em", "-nb", "auto", "-v"], cwd=work_dir, check=True)

    for stage, prev in (("nvt", "em"), ("npt", "nvt"), ("md", "npt")):
        subprocess.run(["gmx", "grompp", "-f", str(mdps[stage]), "-c", f"{prev}.gro", "-p", "topol.top", "-o", f"{stage}.tpr", "-maxwarn", "2"], cwd=work_dir, check=True)
        subprocess.run(["gmx", "mdrun", "-deffnm", stage, "-nb", "auto"], cwd=work_dir, check=True)

    proc_pdb = work_dir / "proc.pdb"
    pdb_chains = _ordered_pdb_chains(proc_pdb)
    if len(pdb_chains) < 2:
        raise ValueError(f"Expected >= 2 chains in {proc_pdb}, found {pdb_chains}")
    binder_ch = "H" if "H" in pdb_chains else ("A" if "A" in pdb_chains else pdb_chains[0])
    target_chains = [c for c in pdb_chains if c != binder_ch]

    raw_ndx = work_dir / "raw_index.ndx"
    subprocess.run(["gmx", "make_ndx", "-f", "md.tpr", "-o", raw_ndx.name], cwd=work_dir, input="q\n", text=True, check=True)
    ndx_cmds, rec_group, lig_group = _build_make_ndx_commands(
        proc_pdb, len(parse_ndx(raw_ndx)), binder_ch, target_chains
    )

    md_ndx = work_dir / "md_index.ndx"
    subprocess.run(
        ["gmx", "make_ndx", "-f", "md.tpr", "-o", md_ndx.name],
        cwd=work_dir,
        input="\n".join(ndx_cmds) + "\n",
        text=True,
        check=True,
    )

    ndx_validations: list[dict[str, Any]] = []
    for t_ch in target_chains:
        ndx_validations.append(
            resolve_groups_by_name(
                md_ndx,
                proc_pdb,
                receptor_name=f"Target_{t_ch}",
                ligand_name=lig_group,
                receptor_chain=t_ch,
                ligand_chain=binder_ch,
            )
        )
    if len(target_chains) > 1:
        groups = parse_ndx(md_ndx)
        counts = count_pdb_atoms_by_group_key(proc_pdb)
        expected_rec = sum(counts[c] for c in target_chains)
        actual_rec = len(groups.get(rec_group, []))
        if actual_rec != expected_rec:
            raise ValueError(f"Combined Target_All atom count mismatch: ndx={actual_rec} vs pdb={expected_rec}")

    rmsf_xvg = work_dir / f"rmsf_{temp_k}K.xvg"
    rms_xvg = work_dir / f"rms_{temp_k}K.xvg"
    gyr_xvg = work_dir / f"gyrate_{temp_k}K.xvg"
    hb_xvg = work_dir / f"hbond_{temp_k}K.xvg"
    subprocess.run(["gmx", "rmsf", "-f", "md.xtc", "-s", "md.tpr", "-n", md_ndx.name, "-o", str(rmsf_xvg), "-res"], cwd=work_dir, input="C-alpha\n", text=True, check=True)
    subprocess.run(["gmx", "rms", "-f", "md.xtc", "-s", "md.tpr", "-n", md_ndx.name, "-o", str(rms_xvg)], cwd=work_dir, input="Backbone\nBackbone\n", text=True, check=True)
    subprocess.run(["gmx", "gyrate", "-f", "md.xtc", "-s", "md.tpr", "-n", md_ndx.name, "-o", str(gyr_xvg)], cwd=work_dir, input="Protein\n", text=True, check=True)
    subprocess.run(["gmx", "hbond", "-f", "md.xtc", "-s", "md.tpr", "-n", md_ndx.name, "-num", str(hb_xvg)], cwd=work_dir, input=f"{rec_group}\n{lig_group}\n", text=True, check=True)

    rmsf_arr = parse_xvg(rmsf_xvg)
    rms_arr = parse_xvg(rms_xvg)
    return {
        "temperature_k": temp_k,
        "rmsf_xvg": str(rmsf_xvg),
        "rms_xvg": str(rms_xvg),
        "gyrate_xvg": str(gyr_xvg),
        "hbond_xvg": str(hb_xvg),
        "ndx_validation": ndx_validations,
        "ca_mean_rmsf_a": round(float(np.mean(rmsf_arr[:, 1]) * 10.0), 4) if len(rmsf_arr) else 0.0,
        "bb_mean_rms_a": round(float(np.mean(rms_arr[:, 1]) * 10.0), 4) if len(rms_arr) else 0.0,
    }


def _select_md_candidates(relax_rows: list[dict[str, Any]], max_md_complexes: int) -> list[dict[str, Any]]:
    if max_md_complexes <= 0 or len(relax_rows) <= max_md_complexes:
        return relax_rows
    vhh_rows = [r for r in relax_rows if "VHH" in r["name"]]
    other_rows = [r for r in relax_rows if "VHH" not in r["name"]]
    selected: list[dict[str, Any]] = []
    if vhh_rows:
        selected.append(min(vhh_rows, key=lambda r: r.get("energy_after_kj", 0.0)))
    if other_rows and len(selected) < max_md_complexes:
        selected.append(min(other_rows, key=lambda r: r.get("energy_after_kj", 0.0)))
    seen = {r["name"] for r in selected}
    for r in sorted(relax_rows, key=lambda x: x.get("energy_after_kj", 0.0)):
        if len(selected) >= max_md_complexes:
            break
        if r["name"] not in seen:
            selected.append(r)
            seen.add(r["name"])
    return selected


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    enforce_no_mmpbsa(args.mmpbsa_ranking)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temps_k = [int(t.strip()) for t in str(args.md_temps).split(",") if t.strip()]
    mdp_map = write_mdp_templates(out_dir, temps_k, md_ns=args.md_ns, seed=args.seed)

    complex_dir = Path(args.complexes_dir)
    pdbs = sorted(complex_dir.glob("*.pdb")) if complex_dir.is_dir() else []
    if not args.dry_run and not pdbs:
        raise FileNotFoundError(f"No complex PDB files found in {complex_dir} during live relax_md run")

    relax_rows: list[dict[str, Any]] = []
    md_rows: list[dict[str, Any]] = []

    if not args.dry_run and pdbs:
        relaxed_dir = out_dir / "openmm_relaxed"
        relaxed_dir.mkdir(parents=True, exist_ok=True)
        for pdb_p in pdbs:
            rel_pdb = relaxed_dir / f"{pdb_p.stem}_openmm.pdb"
            rel_info = relax_with_openmm(pdb_p, rel_pdb, restraint_kcal=args.restraint_kcal, max_iterations=args.max_iterations)
            relax_rows.append({"name": pdb_p.stem, "relaxed_pdb": str(rel_pdb), **rel_info})

        md_candidates = _select_md_candidates(relax_rows, getattr(args, "max_md_complexes", 2))
        for row in md_candidates:
            rel_pdb = Path(row["relaxed_pdb"])
            for temp in temps_k:
                md_res = run_gromacs_pipeline(rel_pdb, out_dir / f"{row['name']}_{temp}K", temp, mdp_map[temp])
                md_rows.append({"name": row["name"], **md_res})

    summary = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "seed": int(args.seed),
        "mmpbsa_ranking": False,
        "restraint_kcal_mol_a2": float(args.restraint_kcal),
        "temperatures_k": temps_k,
        "replicates": int(args.md_replicates),
        "mdp_files": {str(t): {k: str(v) for k, v in d.items()} for t, d in mdp_map.items()},
        "relaxed_count": len(relax_rows),
        "md_runs_count": len(md_rows),
        "relax_rows": relax_rows,
        "md_rows": md_rows,
    }
    (out_dir / "relax_md_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if md_rows:
        with (out_dir / "md_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(md_rows[0].keys()))
            writer.writeheader()
            writer.writerows(md_rows)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tectomor remote OpenMM Amber14 + GROMACS MD worker.")
    p.add_argument("--complexes-dir", type=Path, default=Path("data/complexes/complexes"))
    p.add_argument("--out-dir", type=Path, default=Path("data/results/relax_md"))
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--restraint-kcal", type=float, default=10.0)
    p.add_argument("--max-iterations", type=int, default=500)
    p.add_argument("--md-temps", type=str, default="300,310")
    p.add_argument("--md-ns", type=float, default=0.1)
    p.add_argument("--md-replicates", type=int, default=1)
    p.add_argument("--max-md-complexes", type=int, default=2)
    p.add_argument("--mmpbsa-ranking", action="store_true", help="Forbidden flag; raises ValueError if enabled")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    res = run_worker(args)
    print(json.dumps({"ok": res["ok"], "dry_run": res["dry_run"], "mmpbsa_ranking": res["mmpbsa_ranking"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
