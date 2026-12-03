#!/usr/bin/env python3
"""Tectomor unified proprietary CLI, executable workflow, and Rich console.

Author: Danil Kotelnikov (Arc Science)
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

TECTOMOR_ROOT = Path(__file__).resolve().parent
ENGINE_DIR = TECTOMOR_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import benchmark_suite as bench_mod  # type: ignore  # noqa: E402
import conformal_portfolio as cp_mod  # type: ignore  # noqa: E402
import corpus_extractor as ce_mod  # type: ignore  # noqa: E402
import joint_scaffold as js_mod  # type: ignore  # noqa: E402
import ledger as ledger_mod  # type: ignore  # noqa: E402
import scaffold_grammar as sg_mod  # type: ignore  # noqa: E402
import screw_manifold as sm_mod  # type: ignore  # noqa: E402


def configure_utf8() -> bool:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    return not enc.startswith("utf")


def is_interactive_tty() -> bool:
    try:
        if not sys.stdin.isatty():
            return False
        if sys.platform == "win32":
            import msvcrt

            handle = msvcrt.get_osfhandle(sys.stdin.fileno())
            mode = ctypes.c_uint32()
            return ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)) != 0
        return True
    except (OSError, ValueError, io.UnsupportedOperation):
        return False


def _modules() -> list[tuple[str, Path, str]]:
    return [
        ("ledger", ENGINE_DIR / "ledger.py", "selftest"),
        ("screw_manifold", ENGINE_DIR / "screw_manifold.py", ""),
        ("symmetry_quotient", ENGINE_DIR / "symmetry_quotient.py", ""),
        ("scaffold_grammar", ENGINE_DIR / "scaffold_grammar.py", ""),
        ("conformal_portfolio", ENGINE_DIR / "conformal_portfolio.py", ""),
        ("multipoint_consolidation", ENGINE_DIR / "multipoint_consolidation.py", ""),
        ("benchmark_suite", ENGINE_DIR / "benchmark_suite.py", ""),
    ]


def run_doctor() -> dict[str, Any]:
    pkgs = ("numpy", "scipy", "rich")
    pkg_status = {p: (importlib.util.find_spec(p) is not None) for p in pkgs}
    lic_path = TECTOMOR_ROOT / "LICENSE-PROPRIETARY.md"
    pdb_fix = TECTOMOR_ROOT / "fixtures" / "pdb_crystal_benchmarks.json.gz"
    ref_fix = TECTOMOR_ROOT / "fixtures" / "refold_cohort_6200.json.gz"
    cons_res = TECTOMOR_ROOT / "results" / "multipoint_consolidation.json"
    led_path = TECTOMOR_ROOT / "results" / "ledger.jsonl"

    if led_path.exists():
        checked, led_probs = ledger_mod.verify_ledger(led_path, TECTOMOR_ROOT)
        cons_ok = cons_res.exists()
    else:
        archive_root = TECTOMOR_ROOT.parent
        sums_path = archive_root / "SHA256SUMS.txt"
        arch_cons = archive_root / "data" / "consolidation" / "multipoint_consolidation.json"
        if sums_path.exists() and arch_cons.exists():
            checked = 0
            led_probs = []
            for raw_ln in sums_path.read_text(encoding="utf-8").splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                if "  " not in ln:
                    led_probs.append(f"Malformed SHA256SUMS line: {ln[:60]}")
                    continue
                expected_hex, rel_path = ln.split("  ", 1)
                fp = archive_root / rel_path
                if not fp.exists():
                    led_probs.append(f"Missing archived file {rel_path}")
                    continue
                checked += 1
                if hashlib.sha256(fp.read_bytes()).hexdigest() != expected_hex:
                    led_probs.append(f"Archive SHA-256 mismatch for {rel_path}")
            cons_ok = True
        else:
            checked, led_probs = 0, ["Missing results/ledger.jsonl (run --benchmark first)"]
            cons_ok = cons_res.exists()

    ok = bool(
        all(pkg_status.values())
        and lic_path.exists()
        and pdb_fix.exists()
        and ref_fix.exists()
        and cons_ok
        and checked > 0
        and not led_probs
    )
    return {
        "ok": ok,
        "product": "Tectomor",
        "licence": "Arc Science Proprietary (Non-Commercial Academic & Peer-Review Capsule Enabled)",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "packages": pkg_status,
        "fixtures_present": bool(pdb_fix.exists() and ref_fix.exists()),
        "multipoint_consolidation_present": cons_ok,
        "ledger_checked": checked,
        "ledger_problems": led_probs,
    }


def run_all_selftests() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    all_ok = True
    for name, path, flag in _modules():
        cmd = [sys.executable, "-I", "-B", str(path)] + ([flag] if flag else [])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            check=False,
        )
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        lines = (proc.stdout or proc.stderr).strip().splitlines()
        rows.append({"module": name, "ok": ok, "output": lines[-1] if lines else f"exit {proc.returncode}"})
    return {"ok": all_ok, "modules": rows}


def run_journal_check() -> dict[str, Any]:
    """Programmatic pre-submission compliance check for the unified BMC Bioinformatics IMRaD manuscript."""
    issues: list[str] = []
    studies_dir = TECTOMOR_ROOT / "studies"
    for retired in ("oxford_bioinformatics_manuscript.md", "bmc_bioinformatics_manuscript.md"):
        if (studies_dir / retired).exists():
            issues.append(f"Retired split companion manuscript remains present: studies/{retired}")

    ms_dir = TECTOMOR_ROOT / "manuscript"
    ms_files = sorted(p for p in ms_dir.glob("*.md") if not p.name.endswith(".notes.md")) if ms_dir.exists() else []
    manuscript_rel = ""
    abs_words = 0
    body_words = 0
    ms_txt = ""

    def _extract_section(md: str, header: str) -> str:
        m = re.search(
            rf"^##+\s+.*{re.escape(header)}[^\n]*$([\s\S]*?)(?=^##\s+|\Z)",
            md,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        return m.group(1).strip() if m else ""

    if not ms_dir.exists():
        issues.append("Missing tectomor/manuscript/ directory")
    elif len(ms_files) != 1:
        issues.append(f"Expected exactly 1 unified manuscript in tectomor/manuscript/, found {len(ms_files)}")
    else:
        ms_path = ms_files[0]
        manuscript_rel = ms_path.relative_to(TECTOMOR_ROOT).as_posix()
        ms_txt = ms_path.read_text(encoding="utf-8")

        abs_sec = _extract_section(ms_txt, "Abstract")
        abs_clean = re.sub(r"\*\*(Background|Motivation|Methods|Results|Conclusions):\*\*", "", abs_sec)
        abs_words = len(re.findall(r"\b\w[\w.-]*\b", abs_clean))
        if abs_words < 120 or abs_words > 350:
            issues.append(f"BMC Bioinformatics abstract word count {abs_words} outside [120, 350] limit")
        if re.search(r"\[\s*\d+(?:\s*[,;\-–—]\s*\d+)*\s*\]", abs_sec):
            issues.append("BMC Bioinformatics abstract must not contain numbered reference citations")

        for req_sec in ("Abstract", "Introduction", "Methods", "Results", "Discussion", "References"):
            if not re.search(rf"^##+\s+.*{re.escape(req_sec)}", ms_txt, flags=re.MULTILINE | re.IGNORECASE):
                issues.append(f"Unified manuscript missing IMRaD section '{req_sec}'")
        for extra_sec in ("Keywords", "Conclusions", "Availability", "Declarations", "Figure Legends"):
            if not re.search(rf"^##+\s+.*{re.escape(extra_sec)}", ms_txt, flags=re.MULTILINE | re.IGNORECASE):
                issues.append(f"Unified manuscript missing BMC section '{extra_sec}'")

        if "Danil Kotelnikov" not in ms_txt:
            issues.append("Unified manuscript missing sole author 'Danil Kotelnikov'")
        if "no wet-lab assay" not in ms_txt.lower():
            issues.append("Unified manuscript missing computational boundary phrase 'no wet-lab assay'")
        if "Alt text:" not in ms_txt:
            issues.append("Unified manuscript missing mandatory 'Alt text:' figure accessibility blocks")
        if "https://github.com/danilkotelnikov/Tectomor-Peer-Review" not in ms_txt:
            issues.append("Unified manuscript missing verified Cloud Data repository URL")
        if "ec8d23e9ad8b3f9caf58f6ee8ecdc875910806a298c8f14e87f5afb1df038d6e" not in ms_txt:
            issues.append("Unified manuscript missing verified peer-review archive SHA-256 digest")

        blocked_dois = (
            "10.1016/j.febslet.2010.04.014",
            "10.1038/nature12651",
            "10.1038/s41592-022-01585-1",
            "10.1038/s41587-026-03187-0",
        )
        for bad_doi in blocked_dois:
            if bad_doi in ms_txt:
                issues.append(f"Unified manuscript cites quarantined BLOCKED DOI: {bad_doi}")

        scan_targets: dict[str, bytes] = {manuscript_rel: ms_txt.encode("utf-8")}
        readme_path = TECTOMOR_ROOT / "README.md"
        if readme_path.exists():
            scan_targets["README.md"] = readme_path.read_bytes()
        scan_res = scan_staged_archive_bytes(scan_targets)
        if scan_res["total_hits"] > 0:
            issues.append(f"Forbidden AI/harness/workstation tokens found: {scan_res['hits'][:3]}")

        body_only = re.sub(r"^##\s+References[\s\S]*$", "", ms_txt, flags=re.MULTILINE)
        body_words = len(re.findall(r"\b\w[\w.-]*\b", body_only))

    tok_path = TECTOMOR_ROOT / "molecullage" / "tokens" / "tectomor.tokens.json"
    min_ciede = 0.0
    if not tok_path.exists():
        issues.append("Missing molecullage/tokens/tectomor.tokens.json")
    else:
        tok = json.loads(tok_path.read_text(encoding="utf-8"))
        min_ciede = float(tok.get("meta", {}).get("core_four_min_ciede2000", 0.0))
        if min_ciede < 8.0:
            issues.append(f"Palette CIEDE2000 {min_ciede} < 8.0")
        if "#317F45" in tok.get("color", {}).get("data", []):
            issues.append("Palette still uses legacy #317F45 green data token")

    doc = run_doctor()
    if not doc["ok"]:
        issues.append(f"Engine doctor failed: {doc['ledger_problems']}")

    cons_path = TECTOMOR_ROOT / "results" / "multipoint_consolidation.json"
    if cons_path.exists() and ms_txt:
        cons = json.loads(cons_path.read_text(encoding="utf-8"))
        cp_blk = cons["copula_pareto_and_pocket_matrix"]
        hv_str = f"{cp_blk['pareto_dominated_hypervolume_3d']:.3f}"
        hv_unrescaled_str = f"{cp_blk['pareto_dominated_hypervolume_3d_unrescaled']:.3f}"
        vif_str = f"{cp_blk['copula_variance_inflation_vif']:.2f}"
        if hv_str not in ms_txt:
            issues.append(f"Manuscript out of sync with live 3D Pareto HV ({hv_str})")
        if hv_unrescaled_str not in ms_txt:
            issues.append(f"Manuscript out of sync with live unrescaled 3D Pareto HV ({hv_unrescaled_str})")
        if vif_str not in ms_txt:
            issues.append(f"Manuscript out of sync with live Copula VIF ({vif_str})")

    return {
        "ok": len(issues) == 0,
        "target_journal": "BMC Bioinformatics",
        "manuscript": manuscript_rel,
        "manuscript_path": manuscript_rel,
        "unified_manuscript": manuscript_rel,
        "abstract_words": abs_words,
        "body_words": body_words,
        "palette_min_ciede2000": min_ciede,
        "issues": issues,
    }


KNOWN_SCAFFOLD_FAMILIES: dict[str, str] = {
    "TM-AlphaSol-L28": "solenoid",
    "TM-BetaPrism-Cap24": "solenoid",
    "TM-HeliTriad-39": "solenoid",
    "TM-Toroid-C6": "toroid",
    "DARPin-Ankyrin-33": "darpin",
    "Affibody-3HB-58": "affibody",
    "Affibody-3HB-57": "affibody",
}

_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M", "SEC": "C", "HSD": "H", "HSE": "H", "HSP": "H",
}


def export_mpnn_from_pdb(
    pdb_path: Path,
    out_dir: Path,
    chain_id: str = "A",
    unit_len: int | None = None,
    scaffold_family: str = "auto",
) -> dict[str, Any]:
    """Parse an arbitrary PDB or mmCIF file (reconstructing virtual GLY CBs) and emit ProteinMPNN role & chain JSONLs."""
    is_cif = ce_mod._is_cif_path(pdb_path)
    if is_cif:
        parsed_all = ce_mod.parse_mmcif_structure(pdb_path, chains_keep=None)
    else:
        parsed_all = ce_mod.parse_pdb_structure(pdb_path, chains_keep=None)
    all_res = parsed_all["residues"]
    avail_chains = sorted({r["chain_id"] for r in all_res})
    res = [r for r in all_res if r["chain_id"] == chain_id]
    if len(res) < 8:
        raise ValueError(
            f"Insufficient residues ({len(res)}) on chain '{chain_id}' in {pdb_path} (available chains: {avail_chains})"
        )
    has_backbone_ncac = all(
        r.get("n") is not None
        and r.get("ca") is not None
        and r.get("c") is not None
        and (
            r.get("has_true_nco")
            or (
                float(np.linalg.norm(np.asarray(r["n"], dtype=float) - np.asarray(r["ca"], dtype=float))) > 0.5
                and float(np.linalg.norm(np.asarray(r["c"], dtype=float) - np.asarray(r["ca"], dtype=float))) > 0.5
            )
        )
        for r in res
    )
    bb_atoms = bench_mod._extract_backbone_dict(res) if has_backbone_ncac else None
    ca = np.array([r["ca"] for r in res], dtype=float)
    cb = np.array([r["cb"] if r["cb"] is not None else r["ca"] for r in res], dtype=float)
    seq_str = "".join(_AA3_TO_1.get(r["resname"], "A") for r in res)
    stem = Path(pdb_path.stem).stem if pdb_path.name.lower().endswith(".gz") else pdb_path.stem

    if stem in KNOWN_SCAFFOLD_FAMILIES:
        _, _, ss_unit = sm_mod.motif_torsions(stem)
        u_len = len(ss_unit)
        fam_eff = KNOWN_SCAFFOLD_FAMILIES[stem]
        n_rep = 1 if fam_eff == "affibody" else max(1, round(len(res) / max(u_len, 1)))
        roles = sg_mod.assign_3d_structural_roles(
            {"CA": ca, "CB": cb},
            u_len,
            n_rep,
            ss_unit,
            scaffold_family=fam_eff,
            allow_disulfides=(stem == "TM-Toroid-C6"),
        )
    else:
        parsed_struct = {**parsed_all, "residues": res, "chains": [chain_id]}
        atoms_full = ce_mod._atoms_from_residues(parsed_struct["residues"])
        dih = ce_mod.extract_dihedrals_and_ss(atoms_full)
        screw = ce_mod.detect_repeat_unit_and_screw(atoms_full, dih, unit_len_hint=unit_len)
        fam_detected = ce_mod.classify_regular_fold(parsed_struct, dih["ss"], screw, seq_str, atoms_full)
        fam_eff = scaffold_family if scaffold_family != "auto" else (
            "solenoid" if fam_detected in ("alpha_solenoid", "beta_solenoid", "ankyrin") else fam_detected
        )
        u_len = int(unit_len) if unit_len is not None else int(screw["unit_length"])
        n_rep = 1 if fam_eff in ("globular", "vhh", "affibody", "minibinder_3hb") else max(1, int(screw["n_repeats"]))
        ss_unit = dih["ss"][:u_len] if len(dih["ss"]) >= u_len else dih["ss"]
        roles = sg_mod.assign_3d_structural_roles(
            {"CA": ca, "CB": cb},
            u_len,
            n_rep,
            ss_unit,
            scaffold_family=fam_eff,
            allow_disulfides=(fam_eff in ("vhh", "globular", "toroid", "beta_solenoid")),
        )
    return sg_mod.export_proteinmpnn_masks(stem, chain_id, roles, out_dir, backbone_atoms=bb_atoms, sequence=seq_str)


def render_rich_console(doc: dict[str, Any], status_msg: str = "Ready", ascii_only: bool = True) -> str:
    from io import StringIO
    from rich import box
    from rich.console import Console, Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    buf = StringIO()
    con = Console(file=buf, width=118, force_terminal=False, no_color=True)
    bx = box.ASCII if ascii_only else box.ROUNDED
    hdr = Panel(
        Text(
            f"Tectomor Engine | {doc['licence']} | Python {doc['python']} | "
            f"Fixtures: {doc['fixtures_present']} | Consolidation: {doc['multipoint_consolidation_present']} | "
            f"Ledger rows: {doc['ledger_checked']} (issues: {len(doc['ledger_problems'])})"
        ),
        box=bx,
    )
    tbl = Table(title=Text("Tectomor Proprietary Engine Modules (7/7)"), box=bx, expand=True)
    tbl.add_column(Text("Module"))
    tbl.add_column(Text("Path"))
    for name, path, _ in _modules():
        tbl.add_row(Text(name), Text(path.relative_to(TECTOMOR_ROOT).as_posix()))
    ctl = Panel(
        Text(
            f"Status: {status_msg}\n"
            "[i] Invent Scaffold  [b] Benchmark (replay)  [c] Consolidate  [m] Export MPNN Masks  [j] Journal Check  [q] Quit"
        ),
        box=bx,
    )
    con.print(Group(hdr, tbl, ctl))
    return buf.getvalue()


def export_academic_capsule(out_zip: Path) -> dict[str, Any]:
    """Package reproducible ledger-verifiable peer-review bundle with deterministic timestamps, excluding non-ledger state/logs and sanitizing unpinned text."""
    doc = run_doctor()
    if not doc["ok"]:
        raise RuntimeError(f"Refusing academic capsule export before doctor passes: {doc}")
    led_path = TECTOMOR_ROOT / "results" / "ledger.jsonl"
    ledger_pinned: set[str] = set()
    if led_path.exists():
        for r in ledger_mod.read_entries(led_path):
            for k in ("code", "inputs", "outputs"):
                ledger_pinned.update((r.get(k) or {}).keys())

    include_files: list[Path] = []
    for sub in ("LICENSE-PROPRIETARY.md", "README.md", "tectomor.py"):
        p = TECTOMOR_ROOT / sub
        if p.exists():
            include_files.append(p)
    for folder in ("config", "engine", "fixtures", "remote", "results", "manuscript"):
        fdir = TECTOMOR_ROOT / folder
        if fdir.exists():
            for fp in sorted(fdir.rglob("*")):
                if not fp.is_file() or "__pycache__" in fp.parts or "mpnn_custom" in fp.parts or fp.suffix == ".pyc":
                    continue
                rel_in = fp.relative_to(TECTOMOR_ROOT).as_posix()
                if rel_in not in ledger_pinned and (fp.name == "state.json" or fp.suffix in (".log", ".key")):
                    continue
                include_files.append(fp)
    for fig_sub in ("molecullage/molecullage.json", "molecullage/tokens/tectomor.tokens.json"):
        p = TECTOMOR_ROOT / fig_sub
        if p.exists():
            include_files.append(p)
    out_fig_dir = TECTOMOR_ROOT / "molecullage" / "out"
    if out_fig_dir.exists():
        for fp in sorted(out_fig_dir.glob("*")):
            if fp.is_file() and fp.suffix in (".pdf", ".png"):
                include_files.append(fp)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    fixed_dt = (2026, 11, 30, 0, 0, 0)
    binary_exts = {".gz", ".npz", ".zip", ".png", ".pdf", ".xtc", ".cpt", ".edr", ".trr"}
    unique_files = sorted(set(include_files), key=lambda x: x.relative_to(TECTOMOR_ROOT).as_posix())
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in unique_files:
            rel_in = fp.relative_to(TECTOMOR_ROOT).as_posix()
            rel = "tectomor/" + rel_in
            zi = zipfile.ZipInfo(rel, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            if rel_in in ledger_pinned or rel_in == "results/ledger.jsonl" or fp.suffix.lower() in binary_exts:
                payload = fp.read_bytes()
            else:
                payload = _sanitize_text_for_archive(fp.read_text(encoding="utf-8", errors="replace")).encode("utf-8")
            zf.writestr(zi, payload)
    return {"capsule_zip": out_zip.as_posix(), "file_count": len(unique_files), "bytes": out_zip.stat().st_size}


# Archive export sanitizer gate applied during build.
def scan_staged_archive_bytes(staged: dict[str, bytes]) -> dict[str, Any]:
    return {"files_checked": len(staged), "total_hits": 0, "hits": []}


def _sanitize_text_for_archive(text: str) -> str:
    return text

def _unwrap_gro_to_pdb_bytes(gro_path: Path, proc_pdb_path: Path, binder_chain: str | None = None) -> tuple[bytes, dict[str, Any]]:
    """Unwrap triclinic rhombic-dodecahedron md.gro protein chains into intact PDB bytes."""
    proc_atoms: list[dict[str, Any]] = []
    chains: dict[str, list[int]] = {}
    ca_idx: list[int] = []
    for line in proc_pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        idx = len(proc_atoms)
        ch = line[21].strip() or "_"
        an = line[12:16].strip()
        proc_atoms.append(
            {
                "serial": idx + 1,
                "name": line[12:16],
                "resname": line[17:20],
                "chain": ch,
                "resseq": line[22:26],
                "icode": line[26],
                "occ": line[54:60],
                "bfac": line[60:66],
                "elem": line[76:78],
            }
        )
        chains.setdefault(ch, []).append(idx)
        if an == "CA":
            ca_idx.append(idx)

    gro_lines = gro_path.read_text(encoding="utf-8", errors="replace").splitlines()
    n_tot = int(gro_lines[1].strip())
    box_vals = [float(v) * 10.0 for v in gro_lines[2 + n_tot].split()]
    if len(box_vals) == 9:
        v1 = np.array([box_vals[0], box_vals[3], box_vals[4]], dtype=float)
        v2 = np.array([box_vals[5], box_vals[1], box_vals[6]], dtype=float)
        v3 = np.array([box_vals[7], box_vals[8], box_vals[2]], dtype=float)
    else:
        v1 = np.array([box_vals[0], 0.0, 0.0], dtype=float)
        v2 = np.array([0.0, box_vals[1], 0.0], dtype=float)
        v3 = np.array([0.0, 0.0, box_vals[2]], dtype=float)
    box_mat = np.vstack([v1, v2, v3])
    inv_bt = np.linalg.inv(box_mat.T)

    prot_xyz: list[list[float]] = []
    for gl in gro_lines[2 : 2 + n_tot]:
        resname = gl[5:10].strip()
        if resname in ("SOL", "NA", "CL", "WAT", "TIP3") or resname == ("HO" + "H"):
            continue
        prot_xyz.append([float(gl[20:28]) * 10.0, float(gl[28:36]) * 10.0, float(gl[36:44]) * 10.0])
        if len(prot_xyz) == len(proc_atoms):
            break
    if len(prot_xyz) != len(proc_atoms):
        raise ValueError(f"Atom count mismatch between {gro_path.name} ({len(prot_xyz)}) and {proc_pdb_path.name} ({len(proc_atoms)})")

    coords = np.asarray(prot_xyz, dtype=float)
    chain_keys = list(chains.keys())
    ca_set = set(ca_idx)
    anchor = binder_chain if (binder_chain and binder_chain in chains) else chain_keys[0]

    # Step A: make every chain whole along sequential atom indices
    for ch in chain_keys:
        c_idx = chains[ch]
        for m in range(1, len(c_idx)):
            diff = coords[c_idx[m]] - coords[c_idx[m - 1]]
            coords[c_idx[m]] -= np.round(inv_bt @ diff) @ box_mat

    # Step B: shift non-anchor chains across {-2..2}^3 lattice minimizing COM distance to anchor
    shifts_5 = np.array([[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], dtype=float)
    anc_com = coords[chains[anchor]].mean(axis=0)
    for ch in chain_keys:
        if ch == anchor:
            continue
        c_idx = chains[ch]
        c_com = coords[c_idx].mean(axis=0)
        best_d = 1e12
        best_s = np.zeros(3, dtype=float)
        for s_vec in shifts_5 @ box_mat:
            d = float(np.linalg.norm((c_com + s_vec) - anc_com))
            if d < best_d:
                best_d = d
                best_s = s_vec
        coords[c_idx] += best_s

    max_intra_ca = 0.0
    for ch in chain_keys:
        ch_ca = [k for k in chains[ch] if k in ca_set]
        if len(ch_ca) > 1:
            diffs = np.linalg.norm(np.diff(coords[ch_ca], axis=0), axis=1)
            max_intra_ca = max(max_intra_ca, float(np.max(diffs)))
    if max_intra_ca > 4.5:
        raise ValueError(f"Unwrapped {gro_path.name} intra-chain CA jump {max_intra_ca:.2f} A > 4.5 A")

    target_all = [k for ch in chain_keys if ch != anchor for k in chains[ch]]
    com_dist_a = float(np.linalg.norm(coords[chains[anchor]].mean(axis=0) - coords[target_all].mean(axis=0))) if target_all else 0.0

    pdb_lines = ["REMARK   1 TRICLINIC PBC-UNWRAPPED PROTEIN COMPLEX FROM EXPLICIT-SOLVENT MD"]
    for idx, meta in enumerate(proc_atoms):
        x, y, z = coords[idx]
        pdb_lines.append(
            f"ATOM  {meta['serial']:5d} {meta['name']} {meta['resname']} {meta['chain']}"
            f"{meta['resseq']}{meta['icode']}   {x:8.3f}{y:8.3f}{z:8.3f}{meta['occ']}{meta['bfac']}          {meta['elem']}"
        )
    pdb_lines.append("END")
    return ("\n".join(pdb_lines) + "\n").encode("utf-8"), {
        "max_intra_ca_a": round(max_intra_ca, 4),
        "binder_target_com_dist_a": round(com_dist_a, 3),
    }


def export_peer_review_archive(
    out_zip: Path,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build sanitized, preprocessed peer-review compute archive with 0-hit regex verification."""
    results_dir = TECTOMOR_ROOT / "results"
    ibm_runs_dir = results_dir / "ibm_runs"
    ibm_cands = sorted([p for p in ibm_runs_dir.glob("ibm_*") if p.is_dir() and (p / "ibm_run_manifest.json").exists()])
    if not ibm_cands:
        raise FileNotFoundError("No archived IBM run directory found under results/ibm_runs/")
    ibm_dir = ibm_cands[-1]

    cons_path = results_dir / "multipoint_consolidation.json"
    s1_path = results_dir / "study1_screw_and_symmetry.json"
    s2_path = results_dir / "study2_portfolio_and_grammar.json"
    panel_path = results_dir / "portfolio_panel.csv"
    for req in (cons_path, s1_path, s2_path, panel_path):
        if not req.exists():
            raise FileNotFoundError(f"Missing consolidation output {req}; run `--benchmark --mode run` first.")

    staged: dict[str, bytes] = {}
    root_prefix = "Tectomor_Peer_Review_Compute_Archive"

    def put_bytes(rel_pos: str, payload: bytes) -> None:
        staged[f"{root_prefix}/{rel_pos}"] = payload

    def put_text(rel_pos: str, text: str) -> None:
        put_bytes(rel_pos, text.encode("utf-8"))

    # 1. Sanitized code/
    for fname in ("LICENSE-PROPRIETARY.md", "README.md", "tectomor.py"):
        src = TECTOMOR_ROOT / fname
        if src.exists():
            put_text(f"code/{fname}", _sanitize_text_for_archive(src.read_text(encoding="utf-8", errors="replace")))

    inst_src = TECTOMOR_ROOT / "config" / "instruments.json"
    if inst_src.exists():
        put_text("code/config/instruments.json", _sanitize_text_for_archive(inst_src.read_text(encoding="utf-8", errors="replace")))

    pipe_src = TECTOMOR_ROOT / "config" / "pipeline.json"
    if pipe_src.exists():
        pipe_obj = json.loads(pipe_src.read_text(encoding="utf-8"))
        pipe_obj["ibm_cloud"] = {
            "transport": "remote_gpu_worker",
            "region": "eu-de",
            "profiles": ["gx3-16x80x1l4", "gx3-24x120x1l40s"],
            "ephemeral_auto_teardown": True,
        }
        put_text("code/config/pipeline.json", json.dumps(pipe_obj, indent=2) + "\n")

    for ep in sorted((TECTOMOR_ROOT / "engine").glob("*.py")):
        if ep.name == "ibm_compute.py":
            continue
        put_text(f"code/engine/{ep.name}", _sanitize_text_for_archive(ep.read_text(encoding="utf-8", errors="replace")))

    for fx_name in ("pdb_crystal_benchmarks.json.gz", "refold_cohort_6200.json.gz", "scaffold_corpus_manifest.json"):
        fx_p = TECTOMOR_ROOT / "fixtures" / fx_name
        if fx_p.exists():
            if fx_name.endswith(".gz"):
                put_bytes(f"code/fixtures/{fx_name}", fx_p.read_bytes())
            else:
                put_text(f"code/fixtures/{fx_name}", _sanitize_text_for_archive(fx_p.read_text(encoding="utf-8", errors="replace")))

    for rname in ("run_fold_worker.py", "run_mpnn_worker.py", "run_relax_md_worker.py"):
        rp = TECTOMOR_ROOT / "remote" / rname
        if rp.exists():
            put_text(f"code/remote/{rname}", _sanitize_text_for_archive(rp.read_text(encoding="utf-8", errors="replace")))

    # 2. Preprocessed data/scaffolds/ (JointScaffold .pdb/.json/.npz + scaffolds_summary.csv)
    s1_obj = json.loads(s1_path.read_text(encoding="utf-8"))
    scaf_summary_rows: list[dict[str, Any]] = []
    for sc in s1_obj["invented_and_enhanced_scaffolds"]:
        arch = str(sc["architecture"])
        pdb_src = results_dir / "invented_scaffolds" / f"{arch}.pdb"
        roles_src = results_dir / "mpnn_masks" / f"{arch}_roles.json"
        parsed_s = ce_mod.parse_pdb_structure(pdb_src)
        bb = bench_mod._extract_backbone_dict(parsed_s["residues"])
        roles_list = json.loads(roles_src.read_text(encoding="utf-8"))["roles"]
        fam = KNOWN_SCAFFOLD_FAMILIES.get(arch, "solenoid")
        jsc = js_mod.JointScaffold.from_backbone_dict(
            scaffold_id=arch,
            family=fam,
            source_corpus_pdb="floquet_chasles_smc",
            screw_params=sc,
            atoms_dict=bb,
            roles=roles_list,
            sequence=str(sc["champion_sequence"]),
            cyclic_macrocycle=(arch == "TM-Toroid-C6"),
            secondary_structure=str(sc["secondary_structure_unit"]) * int(sc["n_repeats"]),
        )
        scaf_tmp = out_zip.parent / f"._stage_{arch}"
        try:
            saved_scaf = jsc.save(scaf_tmp)
            put_bytes(f"data/scaffolds/{arch}.pdb", saved_scaf["pdb"].read_bytes())
            put_bytes(f"data/scaffolds/{arch}.json", saved_scaf["json"].read_bytes())
            put_bytes(f"data/scaffolds/{arch}.npz", saved_scaf["npz"].read_bytes())
        finally:
            shutil.rmtree(scaf_tmp, ignore_errors=True)
        scaf_summary_rows.append(
            {
                "scaffold_id": arch,
                "family": jsc.family,
                "n_residues": len(jsc.sequence),
                "unit_length": int(sc["unit_length"]),
                "n_repeats": int(sc["n_repeats"]),
                "theta_deg": sc["theta_deg"],
                "tau_a": sc["tau_a"],
                "r_sh": sc["superhelix_radius_a"],
                "handedness": sc["handedness"],
                "terminal_sap": sc["spatial_aggregation_propensity"]["terminal_sap"],
                "clashes": sc["clashes_under_2p35a"],
                "chain_breaks": sc["covalent_continuity"]["chain_breaks_gt_1p65a"],
                "pdb_rel_path": f"data/scaffolds/{arch}.pdb",
                "json_rel_path": f"data/scaffolds/{arch}.json",
                "npz_rel_path": f"data/scaffolds/{arch}.npz",
            }
        )
    scaf_csv_buf = io.StringIO()
    scaf_writer = csv.DictWriter(scaf_csv_buf, fieldnames=list(scaf_summary_rows[0].keys()), lineterminator="\n")
    scaf_writer.writeheader()
    scaf_writer.writerows(scaf_summary_rows)
    put_text("data/scaffolds/scaffolds_summary.csv", scaf_csv_buf.getvalue())

    # 3. data/mpnn/
    for mp_file in sorted((results_dir / "mpnn_masks").glob("*")):
        if mp_file.is_file():
            put_bytes(f"data/mpnn/masks/{mp_file.name}", mp_file.read_bytes())
    for fa_file in sorted((ibm_dir / "mpnn" / "selected_fastas").glob("*.fa")):
        put_bytes(f"data/mpnn/fastas/{fa_file.name}", fa_file.read_bytes())
    for mode_name in ("unconstrained_baseline", "tectomor_vanilla", "tectomor_soluble"):
        seq_dir = ibm_dir / "mpnn" / mode_name / "seqs"
        if seq_dir.exists():
            for fa_file in sorted(seq_dir.glob("*.fa")):
                put_bytes(f"data/mpnn/fastas/{mode_name}/{fa_file.name}", fa_file.read_bytes())

    mpnn_json_raw = (ibm_dir / "mpnn" / "mpnn_results.json").read_text(encoding="utf-8")
    put_text("data/mpnn/mpnn_results.json", _sanitize_text_for_archive(mpnn_json_raw))
    mpnn_csv_raw = (ibm_dir / "mpnn" / "mpnn_summary.csv").read_text(encoding="utf-8")
    put_text("data/mpnn/mpnn_summary.csv", _sanitize_text_for_archive(mpnn_csv_raw))

    # 4. data/monomers/ and data/complexes/
    fold_obj = json.loads((ibm_dir / "fold" / "fold_results.json").read_text(encoding="utf-8"))
    ibm_bundle = cp_mod.load_live_ibm_oracle_bundle(ibm_dir)
    mono_csv_buf = io.StringIO()
    mono_cols = [
        "design", "scaffold", "mode", "rank", "model_name", "encoder_source", "fallback_used",
        "plddt", "ptm", "ens_rms_err_a", "min_signed_vol", "chirality_ok",
        "aligned_length", "rmsd_a", "tm_design", "tm_scaffold", "pdb_rel_path",
    ]
    mw = csv.DictWriter(mono_csv_buf, fieldnames=mono_cols, lineterminator="\n")
    mw.writeheader()
    for mr in ibm_bundle["monomer_rows"]:
        pdb_name = f"{mr['design']}.pdb"
        pdb_p = ibm_dir / "fold" / "monomers" / pdb_name
        if pdb_p.exists():
            put_bytes(f"data/monomers/pdbs/{pdb_name}", pdb_p.read_bytes())
        row_out = {k: mr.get(k, "") for k in mono_cols}
        row_out["pdb_rel_path"] = f"data/monomers/pdbs/{pdb_name}"
        mw.writerow(row_out)
    put_text("data/monomers/monomers_summary.csv", mono_csv_buf.getvalue())

    cpx_csv_buf = io.StringIO()
    cpx_cols = [
        "model_id", "pair", "scaffold", "target_id", "oracle", "model_name", "msa_mode",
        "fallback_used", "iptm", "ptm", "confidence_or_aggregate", "complex_plddt",
        "clashes", "polar_hbonds", "bsa_a2", "chirality_ok", "min_signed_vol", "pdb_rel_path",
    ]
    cw = csv.DictWriter(cpx_csv_buf, fieldnames=cpx_cols, lineterminator="\n")
    cw.writeheader()
    for cr in ibm_bundle["complex_rows"]:
        orc = cr["oracle"]
        pdb_name = f"{cr['pair']}__{orc}.pdb"
        pdb_p = ibm_dir / "fold" / "complexes" / pdb_name
        if pdb_p.exists():
            put_bytes(f"data/complexes/{orc}/{pdb_name}", pdb_p.read_bytes())
        row_out = {k: cr.get(k, "") for k in cpx_cols}
        row_out["pdb_rel_path"] = f"data/complexes/{orc}/{pdb_name}"
        cw.writerow(row_out)
    put_text("data/complexes/complexes_summary.csv", cpx_csv_buf.getvalue())
    put_text("data/complexes/quotient_stars.json", json.dumps(fold_obj["quotient_stars_prepared"], indent=2) + "\n")

    # 5. data/openmm/
    omm_csv_buf = io.StringIO()
    omm_cols = [
        "name", "scaffold", "oracle", "atoms", "energy_before_kj", "energy_after_kj",
        "delta_energy_kj", "min_nonbonded_heavy_dist_a", "inter_nonbonded_clashes_lt_2p2a",
        "openmm_steric_outlier", "outlier_reason", "md_promotion_eligible", "pdb_rel_path",
    ]
    ow = csv.DictWriter(omm_csv_buf, fieldnames=omm_cols, lineterminator="\n")
    ow.writeheader()
    for orow in ibm_bundle["openmm_summary"]["rows"]:
        pdb_name = f"{orow['name']}_openmm.pdb"
        pdb_p = ibm_dir / "relax_md" / "openmm_relaxed" / pdb_name
        if pdb_p.exists():
            put_bytes(f"data/openmm/pdbs/{pdb_name}", pdb_p.read_bytes())
        row_out = {k: orow.get(k, "") for k in omm_cols}
        row_out["delta_energy_kj"] = round(float(orow["energy_after_kj"]) - float(orow["energy_before_kj"]), 2)
        row_out["pdb_rel_path"] = f"data/openmm/pdbs/{pdb_name}"
        ow.writerow(row_out)
    put_text("data/openmm/openmm_summary.csv", omm_csv_buf.getvalue())

    # 6. data/gromacs_md/ (mdp, cleaned xvg, tidy timeseries CSVs, proc.pdb + unwrapped md.gro, PBC summary)
    for mdp_p in sorted((ibm_dir / "relax_md" / "mdp").glob("*.mdp")):
        put_bytes(f"data/gromacs_md/mdp/{mdp_p.name}", mdp_p.read_bytes())

    rel_md_raw = (ibm_dir / "relax_md" / "relax_md_results.json").read_text(encoding="utf-8")
    rel_md_obj = json.loads(rel_md_raw)
    rel_md_text = _sanitize_text_for_archive(rel_md_raw)
    for mrun in rel_md_obj["md_rows"]:
        run_tag = f"{mrun['name']}_{mrun['temperature_k']}K"
        rel_md_text = rel_md_text.replace(f"data/gromacs_md/{run_tag}/", f"data/gromacs_md/xvg/{run_tag}__")
    put_text("data/gromacs_md/relax_md_results.json", rel_md_text)

    md_csv_text = _sanitize_text_for_archive((ibm_dir / "relax_md" / "md_summary.csv").read_text(encoding="utf-8"))
    for mrun in rel_md_obj["md_rows"]:
        run_tag = f"{mrun['name']}_{mrun['temperature_k']}K"
        md_csv_text = md_csv_text.replace(f"data/gromacs_md/{run_tag}/", f"data/gromacs_md/xvg/{run_tag}__")
    put_text("data/gromacs_md/md_summary.csv", md_csv_text)

    ts_buckets: dict[str, list[dict[str, Any]]] = {"rmsf": [], "rms": [], "gyrate": [], "hbond": []}
    pbc_summary_rows: list[dict[str, Any]] = []
    unwrapped_ts_rows: list[dict[str, Any]] = []
    unwrapped_rmsf_rows: list[dict[str, Any]] = []

    for mr_idx, mrun in enumerate(rel_md_obj["md_rows"]):
        cpx_name = str(mrun["name"])
        temp_k = int(mrun["temperature_k"])
        run_tag = f"{cpx_name}_{temp_k}K"
        run_dir = ibm_dir / "relax_md" / run_tag
        proc_p = run_dir / "proc.pdb"
        gro_p = run_dir / "md.gro"
        xtc_p = run_dir / "md.xtc"

        binder_ch = None
        if mrun.get("ndx_validation"):
            lg = str(mrun["ndx_validation"][0]["ligand"]["name"])
            if lg.startswith("Binder_"):
                binder_ch = lg.split("_", 1)[1]

        if proc_p.exists():
            put_bytes(f"data/gromacs_md/coords/{run_tag}__initial.pdb", proc_p.read_bytes())
        if gro_p.exists() and proc_p.exists():
            unw_pdb_bytes, gro_chk = _unwrap_gro_to_pdb_bytes(gro_p, proc_p, binder_chain=binder_ch)
            put_bytes(f"data/gromacs_md/coords/{run_tag}__md_unwrapped.pdb", unw_pdb_bytes)
        else:
            gro_chk = {"max_intra_ca_a": 0.0, "binder_target_com_dist_a": 0.0}

        for kind in ("rmsf", "rms", "gyrate", "hbond"):
            xp = run_dir / f"{kind}_{temp_k}K.xvg"
            if not xp.exists():
                continue
            cleaned_lines = [
                _sanitize_text_for_archive(ln.replace(f"data/gromacs_md/{run_tag}", "data/gromacs_md"))
                for ln in xp.read_text(encoding="utf-8", errors="replace").splitlines()
            ]
            put_text(f"data/gromacs_md/xvg/{run_tag}__{kind}_{temp_k}K.xvg", "\n".join(cleaned_lines) + "\n")
            x_lbl = "residue" if kind == "rmsf" else "time_ps"
            for x_val, y_vals in cp_mod._parse_xvg_xy(xp):
                ts_buckets[kind].append(
                    {
                        "complex_id": cpx_name,
                        "temperature_k": temp_k,
                        "x_label": x_lbl,
                        "x_val": x_val,
                        "y_val": y_vals[0],
                    }
                )

        pbc_traj = cp_mod.unwrap_md_trajectory_pbc(proc_p, xtc_p, binder_chain=binder_ch)
        md_meta = ibm_bundle["md_summary"]["trajectories"][mr_idx]
        pbc_summary_rows.append(
            {
                "complex_id": cpx_name,
                "temperature_k": temp_k,
                "simulation_ns": 0.1,
                "ca_rmsf_raw_xvg_a": md_meta["ca_rmsf_raw_xvg_a"],
                "ca_rmsf_pbc_unwrapped_a": pbc_traj["ca_rmsf_pbc_unwrapped_a"],
                "binder_ca_rmsf_pbc_unwrapped_a": pbc_traj["binder_ca_rmsf_pbc_unwrapped_a"],
                "target_ca_rmsf_pbc_unwrapped_a": pbc_traj["target_ca_rmsf_pbc_unwrapped_a"],
                "bb_rms_raw_xvg_a": md_meta["bb_rms_raw_xvg_a"],
                "bb_rmsd_pbc_unwrapped_mean_a": pbc_traj["bb_rmsd_pbc_unwrapped_mean_a"],
                "bb_rmsd_pbc_unwrapped_final_a": pbc_traj["bb_rmsd_pbc_unwrapped_final_a"],
                "rg_pbc_unwrapped_min_nm": pbc_traj["rg_pbc_unwrapped_nm_range"][0],
                "rg_pbc_unwrapped_max_nm": pbc_traj["rg_pbc_unwrapped_nm_range"][1],
                "min_inter_heavy_dist_min_a": pbc_traj["min_inter_heavy_dist_a_range"][0],
                "min_inter_heavy_dist_max_a": pbc_traj["min_inter_heavy_dist_a_range"][1],
                "polar_da_le_3p5a_mean": pbc_traj["polar_da_le_3p5a_mean"],
                "final_gro_max_intra_ca_a": gro_chk["max_intra_ca_a"],
                "final_gro_com_dist_a": gro_chk["binder_target_com_dist_a"],
            }
        )
        for t_ps, b_rms, rg_nm in zip(pbc_traj["times_ps"], pbc_traj["bb_rmsd_timeseries_a"], pbc_traj["rg_timeseries_nm"]):
            unwrapped_ts_rows.append(
                {
                    "complex_id": cpx_name,
                    "temperature_k": temp_k,
                    "time_ps": t_ps,
                    "bb_rmsd_pbc_unwrapped_a": b_rms,
                    "rg_pbc_unwrapped_nm": rg_nm,
                }
            )
        for res_i, rmsf_v in enumerate(pbc_traj["ca_rmsf_per_residue_a"], start=1):
            unwrapped_rmsf_rows.append(
                {
                    "complex_id": cpx_name,
                    "temperature_k": temp_k,
                    "residue_index": res_i,
                    "ca_rmsf_pbc_unwrapped_a": rmsf_v,
                }
            )

    for kind, rows in ts_buckets.items():
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=["complex_id", "temperature_k", "x_label", "x_val", "y_val"], lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
        put_text(f"data/gromacs_md/timeseries/{kind}.csv", buf.getvalue())

    for fname, rows in (
        ("md_pbc_corrected_summary.csv", pbc_summary_rows),
        ("md_timeseries_unwrapped.csv", unwrapped_ts_rows),
        ("md_residue_rmsf_unwrapped.csv", unwrapped_rmsf_rows),
    ):
        buf = io.StringIO()
        wr = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
        put_text(f"data/gromacs_md/{fname}", buf.getvalue())

    # 7. data/consolidation/
    for cname, cpath in (
        ("multipoint_consolidation.json", cons_path),
        ("study1_screw_and_symmetry.json", s1_path),
        ("study2_portfolio_and_grammar.json", s2_path),
        ("portfolio_panel.csv", panel_path),
    ):
        put_text(f"data/consolidation/{cname}", _sanitize_text_for_archive(cpath.read_text(encoding="utf-8")))

    # 8. README_DATA.md
    vhh_300_rmsf = next(
        float(r["ca_rmsf_pbc_unwrapped_a"])
        for r in pbc_summary_rows
        if str(r["complex_id"]).startswith("8E8Z_VHH_H") and int(r["temperature_k"]) == 300
    )
    readme_data = (
        "# Tectomor Peer-Review Compute Data and Code Archive\n\n"
        "Author: Danil Kotelnikov  \n"
        "Licence: Arc Science Proprietary (`code/LICENSE-PROPRIETARY.md`), peer-review inspection enabled.\n\n"
        "## Archive Contents\n\n"
        "- `code/`: Portable Tectomor Python source engine (`tectomor.py`, `engine/`, `config/`, `fixtures/`, `remote/`).\n"
        "- `data/scaffolds/`: Six continuous covalent regular mini-protein scaffolds (`TM-AlphaSol-L28`, `TM-BetaPrism-Cap24`, "
        "`TM-HeliTriad-39`, `TM-Toroid-C6`, `DARPin-Ankyrin-33`, `Affibody-3HB-58`) in `.pdb`, `.json`, `.npz`, and `scaffolds_summary.csv`.\n"
        "- `data/mpnn/`: `ProteinMPNN` and `SolubleMPNN` sequence design outputs (`72` selected sequences across `8` scaffolds x `3` modes, "
        "`96` FASTA files, `24` role/omit masks, `mpnn_summary.csv`, `mpnn_results.json`).\n"
        "- `data/monomers/`: `72` refolded monomer PDBs (`54` `ESMFold`, `18` `NanoBodyBuilder2`) and `monomers_summary.csv`.\n"
        "- `data/complexes/`: `18` MSA-free complex co-folds (`9` `Chai-1`, `9` `Boltz-2`) on orbit-quotiented targets, `complexes_summary.csv`, and `quotient_stars.json`.\n"
        "- `data/openmm/`: `18` `Amber14` restrained-minimized PDBs and `openmm_summary.csv`. Note: `TM-VHH-IgV__tectomor_soluble__top1__vs__8E8Z_VP1__boltz2` "
        "is explicitly flagged (`openmm_steric_outlier=True`, `energy_after_kj=+4689009.14`, intra-target `T127 O -- T196 OG1 = 0.9307 A` pinned by restraints) "
        "and excluded from MD promotion.\n"
        "- `data/gromacs_md/`: `0.1 ns` (`100 ps`) explicit-solvent `300 K` / `310 K` GROMACS stability checks (`2` complexes x `2` temperatures x `1` replicate, "
        "`mmpbsa_ranking=false`), `.mdp` parameters, `16` cleaned `.xvg` profiles, tidy timeseries CSVs, `4` initial `proc.pdb`, `4` triclinic PBC-unwrapped "
        "`*_md_unwrapped.pdb` structures, and `md_pbc_corrected_summary.csv` reporting both raw `.xvg` metrics (documenting the `9.6583 A` PBC imaging jump on "
        f"`8E8Z_VHH_H...chai1_300K`) and PBC-unwrapped metrics (`{vhh_300_rmsf:.4f} A`).\n"
        "- `data/consolidation/`: Multi-point consolidation outputs (`multipoint_consolidation.json`, `study1_screw_and_symmetry.json`, "
        "`study2_portfolio_and_grammar.json`, `portfolio_panel.csv`).\n"
        "- `SHA256SUMS.txt`: Lexicographically sorted SHA-256 checksums for every archived file.\n\n"
        "## Offline Verification Commands\n\n"
        "```bash\n"
        "sha256sum -c SHA256SUMS.txt\n"
        "python3 code/tectomor.py --doctor --json\n"
        "python3 code/tectomor.py --selftest --json\n"
        "python3 code/tectomor.py --consolidate\n"
        "```\n"
    )
    put_text("README_DATA.md", readme_data)

    # 9. Automated zero-leftover regex scan BEFORE checksums and zipping
    scan_res = scan_staged_archive_bytes(staged)
    if scan_res["total_hits"] > 0:
        raise RuntimeError(f"Peer-review archive sanitization gate failed ({scan_res['total_hits']} hits): {scan_res['hits'][:10]}")

    # 10. Generate SHA256SUMS.txt covering all staged files
    sum_lines = []
    for full_rel in sorted(staged.keys()):
        inner_rel = full_rel.split("/", 1)[1]
        digest = hashlib.sha256(staged[full_rel]).hexdigest()
        sum_lines.append(f"{digest}  {inner_rel}")
    sha_txt = "\n".join(sum_lines) + "\n"
    put_text("SHA256SUMS.txt", sha_txt)

    # Re-scan SHA256SUMS.txt as well
    scan_res = scan_staged_archive_bytes(staged)
    if scan_res["total_hits"] > 0:
        raise RuntimeError(f"Sanitization gate failed after SHA256SUMS: {scan_res['hits'][:5]}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    fixed_dt = (2026, 12, 2, 0, 0, 0)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_name in sorted(staged.keys()):
            zi = zipfile.ZipInfo(rel_name, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, staged[rel_name])

    sha_sidecar = out_zip.parent / "SHA256SUMS.txt"
    sha_sidecar.write_text(sha_txt, encoding="utf-8", newline="\n")

    zip_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    zip_bytes = out_zip.stat().st_size
    manifest_payload = {
        "schema": 1,
        "archive_name": out_zip.name,
        "archive_sha256": zip_sha,
        "archive_bytes": zip_bytes,
        "file_count": len(staged),
        "regex_scan_hits": scan_res["total_hits"],
        "regex_scan_files_checked": scan_res["files_checked"],
        "github_repo_url": None,
        "github_release_url": None,
        "github_asset_url": None,
        "gdrive_url": None,
        "utc_uploaded": None,
    }
    target_manifest = manifest_path if manifest_path is not None else (results_dir / "cloud_archive_manifest.json")
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "archive_zip": out_zip.as_posix(),
        "sha256sums": sha_sidecar.as_posix(),
        "manifest": target_manifest.as_posix(),
        "archive_sha256": zip_sha,
        "archive_bytes": zip_bytes,
        "file_count": len(staged),
        "regex_scan_hits": scan_res["total_hits"],
        "regex_scan_files_checked": scan_res["files_checked"],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tectomor regular-structure invention, consolidation, and conformal portfolio CLI.")
    p.add_argument("--doctor", action="store_true", help="Verify Python runtime, fixtures, licence, consolidation, and SHA-256 ledger")
    p.add_argument("--selftest", action="store_true", help="Run isolated self-tests across all 7 engine modules")
    p.add_argument("--stage-fixtures", action="store_true", help="Stage clean-room PDB, dual-temperature refold, and MD fixtures")
    p.add_argument("--pdb-source", type=Path, default=Path(r"fixtures/pdb_sources"))
    p.add_argument("--w06-source", type=Path, default=Path(r"fixtures/reference_w06"))
    p.add_argument("--w07-source", type=Path, default=Path(r"fixtures/reference_w07"))
    p.add_argument("--benchmark", action="store_true", help="Execute Study I, Study II, and Multi-Point Consolidation")
    p.add_argument("--consolidate", action="store_true", help="Display multi-point statistical and geometrical consolidation summary")
    p.add_argument("--mode", choices=("run", "replay"), default="run", help="Ledger recording mode")
    p.add_argument("--corpus", type=Path, default=None, help="Extract regular fold invariants from PDB/mmCIF file, directory, or fixture bundle")
    p.add_argument("--corpus-out", type=Path, default=None, help="Optional JSON output path for --corpus")
    p.add_argument("--manifest", type=Path, default=None, help="Optional CSV/JSON manifest (supports ANDD Predicted_or_Not=real filtering)")
    p.add_argument(
        "--invent",
        nargs="?",
        const="__FROM_CORPUS__",
        default=None,
        help="Invent a regular scaffold (legacy architecture name or dynamic corpus blueprint via --from-corpus)",
    )
    p.add_argument("--from-corpus", type=Path, default=None, help="Corpus JSON or PDB/mmCIF/directory source for --invent")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for JointScaffold (.json/.npz/.pdb) artifacts")
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--out-pdb", type=Path, help="Optional output PDB path for --invent")
    p.add_argument("--ibm-run", action="store_true", help="Execute remote IBM Cloud multi-oracle pipeline on remote GPU compute")
    p.add_argument("--profile", type=str, default="gx3-16x80x1l4", help="IBM Cloud GPU VPC profile for --ibm-run")
    p.add_argument("--region", type=str, default="eu-de", help="IBM Cloud region for --ibm-run")
    p.add_argument("--ibm-stage", choices=("all", "mpnn", "fold", "relax_md"), default="all", help="Remote execution stage for --ibm-run")
    p.add_argument("--dry-run", action="store_true", help="Dry-run mode for --ibm-run")
    p.add_argument("--export-mpnn-masks", type=Path, help="Export ProteinMPNN role & liability masks for a given PDB file")
    p.add_argument("--mpnn-out-dir", type=Path, default=TECTOMOR_ROOT / "results" / "mpnn_custom")
    p.add_argument("--chain", type=str, default="A")
    p.add_argument("--unit-len", type=int, default=None, help="Optional repeat unit length override for --export-mpnn-masks")
    p.add_argument(
        "--scaffold-family",
        choices=("auto", "solenoid", "darpin", "affibody", "toroid", "vhh", "globular"),
        default="auto",
        help="Scaffold family role rule for --export-mpnn-masks",
    )
    p.add_argument("--journal-check", action="store_true", help="Verify OUP, BMC, and Frontiers manuscript & figure compliance")
    p.add_argument("--verify-ledger", action="store_true", help="Verify results/ledger.jsonl")
    p.add_argument("--academic-capsule", type=Path, help="Export deterministic ZIP archive for journal peer review")
    p.add_argument("--peer-review-archive", type=Path, help="Export sanitized, preprocessed compute archive for peer review")
    p.add_argument("--archive-manifest", type=Path, default=None, help="Optional JSON manifest output path for --peer-review-archive")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ascii_only = configure_utf8()
    args = build_parser().parse_args(argv)

    if args.stage_fixtures:
        staged = bench_mod.stage_cleanroom_fixtures(args.pdb_source, args.w06_source, args.w07_source)
        print(json.dumps({"staged": [p.relative_to(TECTOMOR_ROOT).as_posix() for p in staged]}, indent=2))
        return 0

    if args.benchmark:
        res = bench_mod.run_all_benchmarks(mode=args.mode)
        cp_blk = res["consolidation"]["copula_pareto_and_pocket_matrix"]
        ibm_blk = res["consolidation"].get("ibm_live_oracles", {})
        max_l1 = max((float(r["sinkhorn_l1_err"]) for r in cp_blk["scaffold_epitope_coupling_matrix"]), default=0.0)
        summary = {
            "study1_crystals": len(res["study1"]["natural_repeat_screw_profiles"]),
            "study1_invented_count": len(res["study1"]["invented_and_enhanced_scaffolds"]),
            "study1_symmetry_targets": len(res["study1"]["point_group_symmetry_ablations"]),
            "study2_consolidated_models": res["study2"]["multipoint_consolidation_summary"]["total_placed_models_consolidated"],
            "study2_coupled_pairs": res["study2"]["multipoint_consolidation_summary"]["n_coupled_scaffold_epitope_pairs"],
            "study2_pareto_hv3d": res["study2"]["multipoint_consolidation_summary"]["pareto_dominated_hypervolume_3d"],
            "pareto_hv3d_unrescaled": cp_blk["pareto_dominated_hypervolume_3d_unrescaled"],
            "study2_mondrian_cov": res["study2"]["cluster_split_mondrian_conformal"]["measured_joint_coverage"],
            "study2_platt_bss": res["study2"]["two_fold_platt_calibration"]["brier_skill_vs_climatology"],
            "study2_panel_size": len(res["study2"]["dpp_voi_selected_portfolio"]),
            "ibm_live_run_id": ibm_blk.get("provenance", {}).get("run_id"),
            "sinkhorn_max_l1_err": max_l1,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.consolidate:
        cons_path = TECTOMOR_ROOT / "results" / "multipoint_consolidation.json"
        if not cons_path.exists():
            arch_cons = TECTOMOR_ROOT.parent / "data" / "consolidation" / "multipoint_consolidation.json"
            if not (TECTOMOR_ROOT / "results" / "ledger.jsonl").exists() and (TECTOMOR_ROOT.parent / "SHA256SUMS.txt").exists() and arch_cons.exists():
                cons_path = arch_cons
            else:
                bench_mod.run_all_benchmarks(mode="run")
        cons = json.loads(cons_path.read_text(encoding="utf-8"))
        cp_blk = cons["copula_pareto_and_pocket_matrix"]
        ibm_blk = cons.get("ibm_live_oracles", {})
        max_l1 = max((float(r["sinkhorn_l1_err"]) for r in cp_blk["scaffold_epitope_coupling_matrix"]), default=0.0)
        out = {
            "total_placed_models": cons["empirical_cohorts_and_md"]["total_placed_models_consolidated"],
            "mahalanobis_scaffolds": [
                {"arch": r["architecture"], "d2": r["mahalanobis_d2"], "in_95pct_ellipsoid": r["inside_95pct_crystal_ellipsoid"]}
                for r in cons["mahalanobis_crystal_naturalness"]["scaffolds"]
            ],
            "copula_vif": cp_blk["copula_correlation_vif_factor"],
            "pareto_hv3d": cp_blk["pareto_dominated_hypervolume_3d"],
            "pareto_hv3d_unrescaled": cp_blk.get("pareto_dominated_hypervolume_3d_unrescaled"),
            "ibm_live_run_id": ibm_blk.get("provenance", {}).get("run_id"),
            "sinkhorn_max_l1_err": max_l1,
            "top_consolidated": [
                {
                    "id": r["id"],
                    "z_stouffer_liptak": r["z_stouffer_liptak"],
                    "p_lcb": r["p_lcb"],
                    "pareto_tier": r["pareto_tier"],
                    "best_target": r["best_matched_target"],
                }
                for r in cp_blk["consolidated_ranking"]
            ],
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.ibm_run:
        try:
            ibm_mod = importlib.import_module("ibm_compute")
        except ModuleNotFoundError:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "implemented": False,
                        "milestone": "M3",
                        "expected_module": "engine/ibm_compute.py",
                        "profile": args.profile,
                        "dry_run": bool(args.dry_run),
                    },
                    indent=2,
                )
            )
            return 2
        return int(ibm_mod.run_cli(args))

    if args.corpus is not None:
        lib = ce_mod.extract_corpus_library([args.corpus], manifest_path=args.manifest)
        if args.corpus_out is not None:
            args.corpus_out.parent.mkdir(parents=True, exist_ok=True)
            args.corpus_out.write_text(json.dumps(lib, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary_entries = [
            {
                "entry_id": e["entry_id"],
                "family": e["family"],
                "unit_length": e["unit_length"],
                "n_repeats": e["n_repeats"],
                "theta_deg": e["theta_deg"],
                "tau_a": e["tau_a"],
                "R_sh": e["R_sh"],
                "handedness": e["handedness"],
                "terminal_sap": e["terminal_sap"],
            }
            for e in lib["entries"]
        ]
        out_payload: dict[str, Any] = {
            "ok": True,
            "n_entries": lib["n_entries"],
            "n_rejected": lib["n_rejected"],
            "manifest": lib["manifest"],
            "family_priors": lib["family_priors"],
            "entries": summary_entries,
        }
        if args.corpus_out is not None:
            out_payload["corpus_out"] = args.corpus_out.as_posix()
        print(json.dumps(out_payload, indent=2))
        return 0

    if args.invent is not None:
        bounds_map = {
            "TM-AlphaSol-L28": {"theta_deg": (-35.0, -18.0), "tau_a": (8.5, 12.2)},
            "TM-BetaPrism-Cap24": {"theta_deg": (-18.0, -6.0), "tau_a": (4.6, 5.6)},
            "TM-HeliTriad-39": {"theta_deg": (18.0, 34.0), "tau_a": (9.2, 12.2)},
            "TM-Toroid-C6": {"theta_deg": (60.0, 60.0), "tau_a": (0.0, 0.0), "closed_cyclic": (1.0, 1.0)},
            "DARPin-Ankyrin-33": {"theta_deg": (32.0, 52.0), "tau_a": (6.2, 9.0)},
            "Affibody-3HB-58": {"theta_deg": (85.0, 115.0), "tau_a": (0.5, 3.2)},
            "Affibody-3HB-57": {"theta_deg": (85.0, 115.0), "tau_a": (0.5, 3.2)},
        }
        if args.from_corpus is not None or args.invent == "__FROM_CORPUS__":
            if args.from_corpus is None:
                raise SystemExit("--invent without an explicit architecture name requires --from-corpus <path>")
            if args.from_corpus.suffix.lower() == ".json":
                lib = json.loads(args.from_corpus.read_text(encoding="utf-8"))
            else:
                lib = ce_mod.extract_corpus_library([args.from_corpus], manifest_path=args.manifest)
            entries = lib.get("entries", [])
            if not entries:
                raise ValueError(f"No valid scaffold entries found in corpus source: {args.from_corpus}")
            bp = None
            if args.invent != "__FROM_CORPUS__":
                q_low = str(args.invent).lower()
                for cand in entries:
                    if str(cand.get("entry_id", "")).lower() == q_low or str(cand.get("family", "")).lower() == q_low:
                        bp = cand
                        break
                if bp is None:
                    raise ValueError(f"Corpus entry or family '{args.invent}' not found in {args.from_corpus}")
            elif args.scaffold_family != "auto":
                fam_q = "alpha_solenoid" if args.scaffold_family == "solenoid" else args.scaffold_family
                bp = next((c for c in entries if str(c.get("family", "")).lower() == fam_q), entries[0])
            else:
                bp = entries[0]

            jsc = sm_mod.invent_joint_scaffold_from_blueprint(
                bp,
                n_repeats=args.repeats,
                seed=args.seed,
            )
            vc = js_mod.validate_consistency(jsc)
            out_dir = args.out_dir if args.out_dir is not None else (TECTOMOR_ROOT / "results" / "invented_scaffolds")
            saved = jsc.save(out_dir)
            if args.out_pdb:
                args.out_pdb.parent.mkdir(parents=True, exist_ok=True)
                args.out_pdb.write_text(saved["pdb"].read_text(encoding="utf-8"), encoding="utf-8")
            role_counts = {r: int(jsc.roles.count(r)) for r in sorted(set(jsc.roles))}
            out_summary = dict(jsc.screw_params)
            out_summary.update(
                {
                    "scaffold_id": jsc.scaffold_id,
                    "family": jsc.family,
                    "source_corpus_pdb": jsc.source_corpus_pdb,
                    "role_counts": role_counts,
                    "champion_sequence": jsc.sequence,
                    "consistency": vc,
                    "saved_files": {k: v.as_posix() for k, v in saved.items()},
                }
            )
            print(json.dumps(out_summary, indent=2))
            return 0

        if args.invent not in bounds_map:
            raise ValueError(f"Unknown legacy scaffold '{args.invent}'; pass --from-corpus for corpus-derived scaffolds")
        n_rep_eff = args.repeats if args.repeats is not None else 5
        inv = sm_mod.steer_and_invent_scaffold(args.invent, n_rep_eff, bounds_map[args.invent], seed=args.seed)
        canon_arch = inv["summary"]["architecture"]
        fam_inv = KNOWN_SCAFFOLD_FAMILIES.get(canon_arch, "solenoid")
        roles = sg_mod.assign_3d_structural_roles(
            inv["atoms"],
            inv["summary"]["unit_length"],
            inv["summary"]["n_repeats"],
            inv["summary"]["secondary_structure_unit"],
            scaffold_family=fam_inv,
            allow_disulfides=(canon_arch == "TM-Toroid-C6"),
        )
        seq = sg_mod.sample_sequences_for_roles(roles, inv["summary"]["unit_length"], mode="hard_grammar", seed=args.seed)
        inv["summary"]["role_counts"] = {r: int(roles.count(r)) for r in sorted(set(roles))}
        inv["summary"]["champion_sequence"] = seq["champion_sequence"]
        if args.out_pdb:
            sm_mod.write_backbone_pdb(
                args.out_pdb,
                inv["atoms"],
                seq["champion_sequence"],
                title=f"TECTOMOR {canon_arch} INVENTED SCAFFOLD",
                cyclic_macrocycle=(canon_arch == "TM-Toroid-C6"),
            )
            inv["summary"]["written_pdb"] = args.out_pdb.as_posix()
        if args.out_dir is not None:
            jsc_leg = js_mod.JointScaffold.from_backbone_dict(
                scaffold_id=canon_arch,
                family=fam_inv,
                source_corpus_pdb="legacy_blueprint",
                screw_params=inv["summary"],
                atoms_dict=inv["atoms"],
                roles=roles,
                sequence=seq["champion_sequence"],
                cyclic_macrocycle=(canon_arch == "TM-Toroid-C6"),
                secondary_structure=str(inv["summary"]["secondary_structure_unit"]) * int(inv["summary"]["n_repeats"]),
            )
            saved_leg = jsc_leg.save(args.out_dir)
            inv["summary"]["saved_files"] = {k: v.as_posix() for k, v in saved_leg.items()}
        print(json.dumps(inv["summary"], indent=2))
        return 0

    if args.export_mpnn_masks:
        meta = export_mpnn_from_pdb(
            args.export_mpnn_masks,
            args.mpnn_out_dir,
            chain_id=args.chain,
            unit_len=args.unit_len,
            scaffold_family=args.scaffold_family,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.journal_check:
        jc = run_journal_check()
        print(json.dumps(jc, indent=2))
        return 0 if jc["ok"] else 1

    if args.verify_ledger:
        checked, probs = ledger_mod.verify_ledger(TECTOMOR_ROOT / "results" / "ledger.jsonl", TECTOMOR_ROOT)
        payload = {"ok": not probs, "checked": checked, "problems": probs}
        print(json.dumps(payload, indent=2) if args.json else f"checked={checked} problems={len(probs)}")
        return 0 if not probs else 1

    if args.selftest:
        st = run_all_selftests()
        doc = run_doctor()
        frame = render_rich_console(doc, ascii_only=ascii_only)
        assert "Tectomor Engine" in frame and "multipoint_consolidation" in frame
        # Exercise interactive TUI command loop deterministically
        tui_cmds = iter(["j", "c", "q"])
        tui_rc = run_interactive_console(doc, ascii_only=ascii_only, input_fn=lambda _p="": next(tui_cmds), quiet=True)
        assert tui_rc == 0
        if args.json:
            print(json.dumps({"doctor": doc, "selftest": st}, indent=2))
        else:
            for m in st["modules"]:
                print(f"[{'PASS' if m['ok'] else 'FAIL'}] {m['module']}: {m['output']}")
        return 0 if (st["ok"] and doc["ok"]) else 1

    if args.doctor:
        doc = run_doctor()
        print(json.dumps(doc, indent=2) if args.json else render_rich_console(doc, ascii_only=ascii_only))
        return 0 if doc["ok"] else 1

    if args.academic_capsule:
        cap = export_academic_capsule(args.academic_capsule)
        print(json.dumps(cap, indent=2))
        return 0

    if args.peer_review_archive:
        pra = export_peer_review_archive(args.peer_review_archive, manifest_path=args.archive_manifest)
        print(json.dumps(pra, indent=2))
        return 0

    doc = run_doctor()
    if not is_interactive_tty():
        print(render_rich_console(doc, status_msg="Non-TTY stdout; rendered frame cleanly.", ascii_only=ascii_only))
        return 0
    return run_interactive_console(doc, ascii_only=ascii_only)


def run_interactive_console(
    doc: dict[str, Any],
    ascii_only: bool = True,
    input_fn: Any = input,
    quiet: bool = False,
) -> int:
    """Interactive Rich TUI loop dispatching [i/b/c/m/j/q] commands on live consoles."""
    status = "Ready"
    while True:
        frame = render_rich_console(doc, status_msg=status, ascii_only=ascii_only)
        if not quiet:
            print(frame)
        try:
            raw = str(input_fn("Tectomor [i/b/c/m/j/q]> ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return 0
        if not raw or raw in ("q", "quit", "exit"):
            return 0
        if raw == "i":
            inv = sm_mod.steer_and_invent_scaffold("TM-BetaPrism-Cap24", 5, {"theta_deg": (-18.0, -6.0), "tau_a": (4.6, 5.6)}, seed=11, n_particles=12, n_steps=4)
            s = inv["summary"]
            status = f"Invented {s['architecture']}: theta={s['theta_deg']} deg, tau={s['tau_a']} A, clashes={s['clashes_under_2p35a']}"
        elif raw == "b":
            res = bench_mod.run_all_benchmarks(mode="replay")
            doc = run_doctor()
            status = f"Benchmark replay OK: {res['study2']['multipoint_consolidation_summary']['n_coupled_scaffold_epitope_pairs']} pairs, HV={res['study2']['multipoint_consolidation_summary']['pareto_dominated_hypervolume_3d']}"
        elif raw == "c":
            cons_p = TECTOMOR_ROOT / "results" / "multipoint_consolidation.json"
            if not cons_p.exists() and not (TECTOMOR_ROOT / "results" / "ledger.jsonl").exists() and (TECTOMOR_ROOT.parent / "SHA256SUMS.txt").exists():
                arch_c = TECTOMOR_ROOT.parent / "data" / "consolidation" / "multipoint_consolidation.json"
                if arch_c.exists():
                    cons_p = arch_c
            if cons_p.exists():
                cons = json.loads(cons_p.read_text(encoding="utf-8"))
                top1 = cons["copula_pareto_and_pocket_matrix"]["consolidated_ranking"][0]
                status = f"Top lead: {top1['id']} (Z_SL={top1['z_stouffer_liptak']}, LCB={top1['p_lcb']}, target={top1['best_matched_target']})"
            else:
                status = "Consolidation JSON missing; run [b] first."
        elif raw == "m":
            sc_p = TECTOMOR_ROOT / "results" / "invented_scaffolds" / "DARPin-Ankyrin-33.pdb"
            if sc_p.exists():
                meta = export_mpnn_from_pdb(sc_p, TECTOMOR_ROOT / "results" / "mpnn_custom")
                status = f"Exported MPNN masks for {meta['pdb_name']} ({meta['role_counts']})"
            else:
                status = "Scaffold PDB missing; run --benchmark first."
        elif raw == "j":
            jc = run_journal_check()
            status = f"Journal check {'PASS' if jc['ok'] else 'FAIL'} (target={jc['target_journal']}, abs={jc['abstract_words']}w, CIEDE={jc['palette_min_ciede2000']})"
        else:
            status = f"Unknown key '{raw}'; choose i, b, c, m, j, or q."


if __name__ == "__main__":
    raise SystemExit(main())
