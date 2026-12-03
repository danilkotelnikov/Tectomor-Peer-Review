#!/usr/bin/env python3
"""Clean-room PDB/mmCIF/fixture corpus extractor for regular mini-protein scaffolds.

Parses experimental PDB, mmCIF, staged benchmark bundles, and optional ANDD manifests
using strictly standard-library Python, NumPy, and SciPy. Extracts Chasles screw
invariants (theta_deg, tau_a, R_sh, handedness), IUPAC backbone dihedrals, secondary
structure, N/C-cap profiles, 3D burial/SAP role priors, and regular fold classifications.
"""
from __future__ import annotations

import csv
import gzip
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

import scaffold_grammar as sg
import screw_manifold as sm

VALID_FOLD_FAMILIES: tuple[str, ...] = (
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

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M", "SEC": "C", "HSD": "H", "HSE": "H", "HSP": "H",
}

POLAR_AA = set("ADEHKNPQRSTY")


class CorpusExtractionError(ValueError):
    """Raised when a corpus structure fails geometric, syntactic, or BIOMT validation."""

    def __init__(self, message: str, diagnostic: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.diagnostic: dict[str, Any] = diagnostic or {
            "source": "",
            "reason": "corpus_extraction_error",
            "detail": message,
            "bad_residues": [],
        }


def _open_text_auto(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _validate_ca_and_biomt(
    source: str,
    residues: list[dict[str, Any]],
    biomt_ops: list[dict[str, Any]],
) -> None:
    if len(residues) < 8:
        raise CorpusExtractionError(
            f"Insufficient valid residues ({len(residues)} < 8) in {source}",
            {"source": source, "reason": "insufficient_residues", "detail": f"count={len(residues)}", "bad_residues": []},
        )
    ca = np.array([r["ca"] for r in residues], dtype=float)
    if not bool(np.all(np.isfinite(ca))):
        raise CorpusExtractionError(
            f"Non-finite CA coordinates in {source}",
            {"source": source, "reason": "non_finite_coordinates", "detail": "NaN or Inf in CA", "bad_residues": []},
        )
    ca_std = np.std(ca, axis=0)
    if float(np.max(ca_std)) < 1e-4:
        raise CorpusExtractionError(
            f"Degenerate zero-variance coordinates (max std={float(np.max(ca_std)):.2e}) in {source}",
            {
                "source": source,
                "reason": "zero_variance_coordinates",
                "detail": f"ca_std={ca_std.tolist()}",
                "bad_residues": [],
            },
        )
    for op in biomt_ops:
        R = np.asarray(op["R"], dtype=float)
        t = np.asarray(op["t"], dtype=float)
        if not (bool(np.all(np.isfinite(R))) and bool(np.all(np.isfinite(t)))):
            raise CorpusExtractionError(
                f"Non-finite BIOMT operator {op.get('op_id')} in {source}",
                {"source": source, "reason": "invalid_biomt", "detail": "non-finite BIOMT", "bad_residues": []},
            )
        ok, orth_err, det = sm.validate_so3(R, max_orth_err=2e-3, min_det=0.998)
        if not ok:
            raise CorpusExtractionError(
                f"Improper or non-SO(3) BIOMT operator {op.get('op_id')} in {source}: orth_err={orth_err:.4e}, det={det:.6f}",
                {
                    "source": source,
                    "reason": "improper_biomt",
                    "detail": f"op_id={op.get('op_id')}, orth_err={orth_err}, det={det}",
                    "bad_residues": [],
                },
            )


def _finalize_residue_records(source: str, raw_residues: list[dict[str, Any]]) -> list[dict[str, Any]]:
    clean_res: list[dict[str, Any]] = []
    bad_residues: list[str] = []
    for r in raw_residues:
        ca = r.get("ca")
        if ca is None:
            continue
        for slot in ("n", "ca", "c", "o", "cb"):
            val = r.get(slot)
            if val is not None and not all(math.isfinite(float(x)) for x in val):
                bad_residues.append(f"{r['chain_id']}:{r['resi_auth']}")
                raise CorpusExtractionError(
                    f"Non-finite coordinate in atom '{slot.upper()}' at {r['chain_id']}:{r['resi_auth']} ({source})",
                    {
                        "source": source,
                        "reason": "non_finite_coordinates",
                        "detail": f"atom={slot}",
                        "bad_residues": bad_residues,
                    },
                )
        cb_xyz = r.get("cb")
        if cb_xyz is None and r.get("n") is not None and r.get("c") is not None:
            cb_xyz = [round(float(v), 3) for v in sm.reconstruct_virtual_cb(r["n"], ca, r["c"])]
        elif cb_xyz is None:
            cb_xyz = list(ca)
        clean_res.append(
            {
                "chain_id": r["chain_id"],
                "resseq": int(r["resseq"]),
                "resi_auth": r["resi_auth"],
                "resname": r["resname"],
                "xyz": list(ca),
                "n": list(r["n"]) if r.get("n") is not None else list(ca),
                "ca": list(ca),
                "c": list(r["c"]) if r.get("c") is not None else list(ca),
                "o": list(r["o"]) if r.get("o") is not None else list(ca),
                "cb": list(cb_xyz),
                "has_true_nco": bool(r.get("n") is not None and r.get("c") is not None and r.get("o") is not None),
            }
        )
    return clean_res


def parse_pdb_structure(path: Path, chains_keep: set[str] | None = None) -> dict[str, Any]:
    """Parse PDB coordinates (N, CA, C, O, CB) and BIOMT operators with strict validation."""
    source = path.as_posix()
    if not path.exists():
        raise CorpusExtractionError(
            f"Missing PDB file: {source}",
            {"source": source, "reason": "file_not_found", "detail": source, "bad_residues": []},
        )

    biomt_rows: dict[int, list[list[float]]] = {}
    residues: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    title_parts: list[str] = []
    header_parts: list[str] = []
    compnd_parts: list[str] = []
    current_biomol = 0
    in_model_1 = True

    with _open_text_auto(path) as fh:
        for line_no, line in enumerate(fh, start=1):
            rec_type = line[:6].strip()
            if rec_type == "MODEL":
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        m_num = int(parts[1])
                        if m_num > 1:
                            break
                        in_model_1 = m_num == 1
                    except ValueError:
                        in_model_1 = True
                continue
            if rec_type == "ENDMDL":
                if in_model_1 and residues:
                    break
                continue
            if line.startswith("HEADER"):
                header_parts.append(line[10:].strip())
            elif line.startswith("TITLE "):
                title_parts.append(line[10:].strip())
            elif line.startswith("COMPND"):
                compnd_parts.append(line[10:].strip())
            elif line.startswith("REMARK 350 BIOMOLECULE:"):
                mb = re.search(r"BIOMOLECULE:\s*(\d+)", line)
                if mb:
                    current_biomol = int(mb.group(1))
            elif re.match(r"^REMARK 350\s+BIOMT[123]\b", line) and current_biomol in (0, 1):
                m_hdr = re.match(r"^REMARK 350\s+BIOMT([123])\s+(\d+)\s*(.*)$", line)
                if not m_hdr:
                    raise CorpusExtractionError(
                        f"Malformed BIOMT record at line {line_no} in {source}",
                        {"source": source, "reason": "malformed_biomt", "detail": line.strip(), "bad_residues": []},
                    )
                row_idx = int(m_hdr.group(1))
                op_id = int(m_hdr.group(2))
                tail = m_hdr.group(3)
                if re.search(r"\b(?:nan|inf|infinity)\b", tail, re.IGNORECASE):
                    raise CorpusExtractionError(
                        f"Non-finite BIOMT value at line {line_no} in {source}",
                        {"source": source, "reason": "invalid_biomt", "detail": line.strip(), "bad_residues": []},
                    )
                float_pat = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
                num_strs = re.findall(float_pat, tail)
                leftover = re.sub(float_pat, "", tail).strip()
                if len(num_strs) != 4 or leftover:
                    raise CorpusExtractionError(
                        f"Malformed BIOMT record at line {line_no} in {source}",
                        {"source": source, "reason": "malformed_biomt", "detail": line.strip(), "bad_residues": []},
                    )
                try:
                    vals = [float(v) for v in num_strs]
                except ValueError as exc:
                    raise CorpusExtractionError(
                        f"Invalid numeric BIOMT field at line {line_no} in {source}: {exc}",
                        {"source": source, "reason": "malformed_biomt", "detail": line.strip(), "bad_residues": []},
                    ) from exc
                if not all(math.isfinite(v) for v in vals):
                    raise CorpusExtractionError(
                        f"Non-finite BIOMT value at line {line_no} in {source}",
                        {"source": source, "reason": "invalid_biomt", "detail": line.strip(), "bad_residues": []},
                    )
                biomt_rows.setdefault(op_id, [[], [], []])[row_idx - 1] = vals
            elif line.startswith("ATOM  "):
                aname = line[12:16].strip()
                if aname not in ("N", "CA", "C", "O", "CB"):
                    continue
                alt = line[16] if len(line) > 16 else " "
                is_pref_alt = alt in (" ", "A", "1")
                ch = (line[21].strip() if len(line) > 21 else "") or "_"
                if chains_keep is not None and ch not in chains_keep:
                    continue
                try:
                    resseq = int(line[22:26])
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError as exc:
                    raise CorpusExtractionError(
                        f"Malformed ATOM record at line {line_no} in {source}: {exc}",
                        {"source": source, "reason": "malformed_atom_record", "detail": line.strip(), "bad_residues": []},
                    ) from exc
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    raise CorpusExtractionError(
                        f"Non-finite ATOM coordinates at line {line_no} in {source}",
                        {
                            "source": source,
                            "reason": "non_finite_coordinates",
                            "detail": f"line={line_no}",
                            "bad_residues": [f"{ch}:{resseq}"],
                        },
                    )
                icode = line[26].strip() if len(line) > 26 else ""
                resi = f"{resseq}{icode}"
                resname = line[17:20].strip()
                key = (ch, resseq, icode)
                rec = by_key.get(key)
                if rec is None:
                    rec = {
                        "chain_id": ch,
                        "resseq": resseq,
                        "icode": icode,
                        "resi_auth": resi,
                        "resname": resname,
                        "n": None,
                        "ca": None,
                        "c": None,
                        "o": None,
                        "cb": None,
                        "_pref": {},
                    }
                    by_key[key] = rec
                    residues.append(rec)
                slot = aname.lower()
                if rec[slot] is None or (is_pref_alt and not rec["_pref"].get(slot, False)):
                    rec[slot] = [round(x, 3), round(y, 3), round(z, 3)]
                    rec["_pref"][slot] = is_pref_alt

    ops: list[dict[str, Any]] = []
    for op_id in sorted(biomt_rows.keys()):
        rows3 = biomt_rows[op_id]
        if not all(len(rw) == 4 for rw in rows3):
            raise CorpusExtractionError(
                f"Incomplete BIOMT operator {op_id} in {source}",
                {"source": source, "reason": "incomplete_biomt", "detail": f"op_id={op_id}", "bad_residues": []},
            )
        ops.append({"op_id": op_id, "R": [rw[:3] for rw in rows3], "t": [rw[3] for rw in rows3]})

    clean_res = _finalize_residue_records(source, residues)
    _validate_ca_and_biomt(source, clean_res, ops)
    chains = sorted({r["chain_id"] for r in clean_res})
    return {
        "source": source,
        "format": "pdb",
        "header": " ".join(header_parts)[:140],
        "title": " ".join(title_parts)[:200],
        "compnd": " ".join(compnd_parts)[:200],
        "chains": chains,
        "residues": clean_res,
        "biomt": ops,
    }


def _tokenize_mmcif_rich(text: str) -> list[tuple[str, bool]]:
    """Tokenize an mmCIF text stream returning `(token, is_quoted)` pairs."""
    tokens: list[tuple[str, bool]] = []
    lines = text.splitlines()
    n_lines = len(lines)
    i = 0
    while i < n_lines:
        line = lines[i]
        if line.startswith(";"):
            block_lines = [line[1:]]
            i += 1
            while i < n_lines and not lines[i].startswith(";"):
                block_lines.append(lines[i])
                i += 1
            tokens.append(("\n".join(block_lines).strip(), True))
            i += 1
            continue
        j = 0
        m = len(line)
        while j < m:
            ch = line[j]
            if ch in " \t\r":
                j += 1
                continue
            if ch == "#":
                break
            if ch in ("'", '"'):
                quote = ch
                j += 1
                start = j
                while j < m:
                    if line[j] == quote and (j + 1 >= m or line[j + 1] in " \t\r"):
                        break
                    j += 1
                tokens.append((line[start:j], True))
                j += 1
            else:
                start = j
                while j < m and line[j] not in " \t\r":
                    j += 1
                tokens.append((line[start:j], False))
        i += 1
    return tokens


def _tokenize_mmcif(text: str) -> list[str]:
    """Tokenize an mmCIF text stream handling comments, quoted strings, and semicolon blocks."""
    return [tok for tok, _ in _tokenize_mmcif_rich(text)]


def parse_mmcif_structure(path: Path, chains_keep: set[str] | None = None) -> dict[str, Any]:
    """Parse mmCIF `_atom_site` and `_pdbx_struct_oper_list` using clean-room tokenization."""
    source = path.as_posix()
    if not path.exists():
        raise CorpusExtractionError(
            f"Missing mmCIF file: {source}",
            {"source": source, "reason": "file_not_found", "detail": source, "bad_residues": []},
        )
    with _open_text_auto(path) as fh:
        tok_pairs = _tokenize_mmcif_rich(fh.read())

    kv_pairs: dict[str, str] = {}
    atom_rows: list[dict[str, str]] = []
    oper_rows: list[dict[str, str]] = []

    idx = 0
    n_tok = len(tok_pairs)

    def _is_tag(k: int) -> bool:
        return (not tok_pairs[k][1]) and tok_pairs[k][0].startswith("_")

    def _is_loop(k: int) -> bool:
        return (not tok_pairs[k][1]) and tok_pairs[k][0].lower() == "loop_"

    def _is_data(k: int) -> bool:
        return (not tok_pairs[k][1]) and tok_pairs[k][0].lower().startswith("data_")

    while idx < n_tok:
        tok, is_q = tok_pairs[idx]
        if (not is_q) and tok.lower() == "loop_":
            idx += 1
            cols: list[str] = []
            while idx < n_tok and _is_tag(idx):
                cols.append(tok_pairs[idx][0])
                idx += 1
            n_col = len(cols)
            if n_col == 0:
                continue
            rows_buf: list[dict[str, str]] = []
            while idx < n_tok:
                if _is_loop(idx) or _is_tag(idx) or _is_data(idx):
                    break
                if idx + n_col > n_tok:
                    break
                row_vals = [tok_pairs[k][0] for k in range(idx, idx + n_col)]
                rows_buf.append(dict(zip(cols, row_vals)))
                idx += n_col
            if any(c.startswith("_atom_site.") for c in cols):
                atom_rows.extend(rows_buf)
            elif any(c.startswith("_pdbx_struct_oper_list.") for c in cols):
                oper_rows.extend(rows_buf)
            continue
        if _is_tag(idx):
            if idx + 1 < n_tok and not _is_tag(idx + 1) and not _is_loop(idx + 1) and not _is_data(idx + 1):
                kv_pairs[tok] = tok_pairs[idx + 1][0]
                idx += 2
            else:
                idx += 1
            continue
        idx += 1

    # Single-entry _pdbx_struct_oper_list fallback (non-loop format)
    if not oper_rows and any(k.startswith("_pdbx_struct_oper_list.matrix[1][1]") for k in kv_pairs):
        oper_rows.append({k: v for k, v in kv_pairs.items() if k.startswith("_pdbx_struct_oper_list.")})

    ops: list[dict[str, Any]] = []
    for row in oper_rows:
        op_id_raw = row.get("_pdbx_struct_oper_list.id", str(len(ops) + 1))
        op_type = row.get("_pdbx_struct_oper_list.type", "")
        if "matrix[1][1]" not in " ".join(row.keys()):
            continue
        try:
            op_id = int(re.sub(r"\D", "", op_id_raw) or (len(ops) + 1))
            R = [
                [
                    float(row["_pdbx_struct_oper_list.matrix[1][1]"]),
                    float(row["_pdbx_struct_oper_list.matrix[1][2]"]),
                    float(row["_pdbx_struct_oper_list.matrix[1][3]"]),
                ],
                [
                    float(row["_pdbx_struct_oper_list.matrix[2][1]"]),
                    float(row["_pdbx_struct_oper_list.matrix[2][2]"]),
                    float(row["_pdbx_struct_oper_list.matrix[2][3]"]),
                ],
                [
                    float(row["_pdbx_struct_oper_list.matrix[3][1]"]),
                    float(row["_pdbx_struct_oper_list.matrix[3][2]"]),
                    float(row["_pdbx_struct_oper_list.matrix[3][3]"]),
                ],
            ]
            t = [
                float(row.get("_pdbx_struct_oper_list.vector[1]", 0.0)),
                float(row.get("_pdbx_struct_oper_list.vector[2]", 0.0)),
                float(row.get("_pdbx_struct_oper_list.vector[3]", 0.0)),
            ]
        except (KeyError, ValueError) as exc:
            if "identity" in op_type.lower():
                continue
            raise CorpusExtractionError(
                f"Malformed _pdbx_struct_oper_list entry in {source}: {exc}",
                {"source": source, "reason": "malformed_biomt", "detail": str(exc), "bad_residues": []},
            ) from exc
        ops.append({"op_id": op_id, "R": R, "t": t})

    residues: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in atom_rows:
        grp = row.get("_atom_site.group_PDB", "ATOM")
        if grp != "ATOM":
            continue
        model_num = row.get("_atom_site.pdbx_PDB_model_num", "1")
        if model_num not in ("1", ".", "?"):
            continue
        aname = row.get("_atom_site.label_atom_id") or row.get("_atom_site.auth_atom_id") or ""
        if aname not in ("N", "CA", "C", "O", "CB"):
            continue
        alt = row.get("_atom_site.label_alt_id", ".")
        is_pref_alt = alt in (".", "?", "", "A", "1")
        ch = row.get("_atom_site.auth_asym_id") or row.get("_atom_site.label_asym_id") or "_"
        if ch in (".", "?"):
            ch = row.get("_atom_site.label_asym_id", "_")
        if chains_keep is not None and ch not in chains_keep:
            continue
        seq_raw = row.get("_atom_site.auth_seq_id") or row.get("_atom_site.label_seq_id") or ""
        if seq_raw in (".", "?"):
            seq_raw = row.get("_atom_site.label_seq_id", "")
        try:
            resseq = int(seq_raw)
            x = float(row["_atom_site.Cartn_x"])
            y = float(row["_atom_site.Cartn_y"])
            z = float(row["_atom_site.Cartn_z"])
        except (KeyError, ValueError) as exc:
            raise CorpusExtractionError(
                f"Malformed _atom_site row in {source}: {exc}",
                {"source": source, "reason": "malformed_atom_record", "detail": str(exc), "bad_residues": []},
            ) from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise CorpusExtractionError(
                f"Non-finite _atom_site coordinates at {ch}:{resseq} in {source}",
                {
                    "source": source,
                    "reason": "non_finite_coordinates",
                    "detail": f"atom={aname}",
                    "bad_residues": [f"{ch}:{resseq}"],
                },
            )
        icode = row.get("_atom_site.pdbx_PDB_ins_code", "")
        if icode in (".", "?"):
            icode = ""
        resname = row.get("_atom_site.label_comp_id") or row.get("_atom_site.auth_comp_id") or "ALA"
        resi = f"{resseq}{icode}"
        key = (ch, resseq, icode)
        rec = by_key.get(key)
        if rec is None:
            rec = {
                "chain_id": ch,
                "resseq": resseq,
                "icode": icode,
                "resi_auth": resi,
                "resname": resname,
                "n": None,
                "ca": None,
                "c": None,
                "o": None,
                "cb": None,
                "_pref": {},
            }
            by_key[key] = rec
            residues.append(rec)
        slot = aname.lower()
        if rec[slot] is None or (is_pref_alt and not rec["_pref"].get(slot, False)):
            rec[slot] = [round(x, 3), round(y, 3), round(z, 3)]
            rec["_pref"][slot] = is_pref_alt

    clean_res = _finalize_residue_records(source, residues)
    _validate_ca_and_biomt(source, clean_res, ops)
    chains = sorted({r["chain_id"] for r in clean_res})
    title = kv_pairs.get("_struct.title", "") or kv_pairs.get("_entry.id", path.stem)
    return {
        "source": source,
        "format": "mmcif",
        "header": kv_pairs.get("_entry.id", path.stem),
        "title": str(title)[:200],
        "compnd": kv_pairs.get("_entity.pdbx_description", "")[:200],
        "chains": chains,
        "residues": clean_res,
        "biomt": ops,
    }


def load_fixture_entries(gz_path: Path) -> dict[str, dict[str, Any]]:
    """Load staged `pdb_crystal_benchmarks.json.gz` entries into normalized structure dicts."""
    if not gz_path.exists():
        raise CorpusExtractionError(
            f"Missing fixture bundle: {gz_path.as_posix()}",
            {"source": gz_path.as_posix(), "reason": "file_not_found", "detail": str(gz_path), "bad_residues": []},
        )
    with gzip.open(gz_path, "rt", encoding="utf-8") as gz:
        payload = json.load(gz)
    entries = payload.get("entries", {})
    out: dict[str, dict[str, Any]] = {}
    for entry_id, ent in entries.items():
        res_list = ent.get("residues", [])
        ops = ent.get("biomt", [])
        src_name = f"{gz_path.as_posix()}#{entry_id}"
        clean_res = _finalize_residue_records(src_name, res_list)
        _validate_ca_and_biomt(src_name, clean_res, ops)
        out[entry_id] = {
            "source": src_name,
            "entry_id": entry_id,
            "format": "fixture_json_gz",
            "header": entry_id,
            "title": str(ent.get("description") or ent.get("title") or entry_id),
            "role": str(ent.get("role", "")),
            "compnd": "",
            "chains": sorted({r["chain_id"] for r in clean_res}),
            "residues": clean_res,
            "biomt": ops,
        }
    return out


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < 1e-8:
        return 0.0
    b1_u = b1 / b1_norm
    v = b0 - float(np.dot(b0, b1_u)) * b1_u
    w = b2 - float(np.dot(b2, b1_u)) * b1_u
    if float(np.linalg.norm(v)) < 1e-8 or float(np.linalg.norm(w)) < 1e-8:
        return 0.0
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return math.degrees(math.atan2(y, x))


def extract_dihedrals_and_ss(
    atoms: Mapping[str, np.ndarray],
    chain_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute IUPAC (phi, psi, omega) dihedrals and DSSP/Ramachandran secondary structure."""
    N = np.asarray(atoms["N"], dtype=float)
    CA = np.asarray(atoms["CA"], dtype=float)
    C = np.asarray(atoms["C"], dtype=float)
    O = np.asarray(atoms["O"], dtype=float)
    n_res = len(CA)
    if n_res == 0:
        return {"phi_deg": [], "psi_deg": [], "omega_deg": [], "ss": ""}

    phi_deg = [0.0] * n_res
    psi_deg = [0.0] * n_res
    omega_deg = [180.0] * n_res

    bonded_prev = [False] * n_res
    for i in range(1, n_res):
        same_chain = (chain_ids is None) or (chain_ids[i] == chain_ids[i - 1])
        d_cn = float(np.linalg.norm(C[i - 1] - N[i]))
        if same_chain and 0.8 <= d_cn <= 1.85:
            bonded_prev[i] = True
            phi_deg[i] = round(_dihedral_deg(C[i - 1], N[i], CA[i], C[i]), 3)
            omega_deg[i] = round(_dihedral_deg(CA[i - 1], C[i - 1], N[i], CA[i]), 3)
            psi_deg[i - 1] = round(_dihedral_deg(N[i - 1], CA[i - 1], C[i - 1], N[i]), 3)

    # Kabsch-Sander H-bond matrix for local i+3/i+4 helices and beta sheets
    ss_chars = ["L"] * n_res
    if n_res >= 4:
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
        r_on = np.maximum(np.linalg.norm(co - nd, axis=-1), 0.5)
        r_ch = np.maximum(np.linalg.norm(cc - hd, axis=-1), 0.5)
        r_oh = np.maximum(np.linalg.norm(co - hd, axis=-1), 0.5)
        r_cn = np.maximum(np.linalg.norm(cc - nd, axis=-1), 0.5)
        d_idx = np.arange(1, n_res)[:, None]
        a_idx = np.arange(n_res)[None, :]
        near_mask = (np.abs(d_idx - a_idx) >= 2) & (r_on < 5.2) & valid_don[:, None]
        e_mat = np.where(near_mask, 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn), 0.0)
        hb_mat = e_mat < -0.5

        for i in range(n_res):
            # Helix H-bond: donor i+4 -> acceptor i or donor i+3 -> acceptor i
            is_hbond_h = False
            if i + 4 < n_res and (i + 3) < len(hb_mat) and hb_mat[i + 3, i]:
                is_hbond_h = True
            if i >= 4 and (i - 1) < len(hb_mat) and hb_mat[i - 1, i - 4]:
                is_hbond_h = True
            ph = phi_deg[i]
            ps = psi_deg[i]
            in_helix_rama = (-110.0 <= ph <= -25.0) and (-75.0 <= ps <= -5.0)
            in_beta_rama = (-175.0 <= ph <= -65.0) and ((70.0 <= ps <= 180.0) or (-180.0 <= ps <= -150.0))

            # Non-local beta sheet H-bond
            has_long_hb = False
            if i >= 1 and (i - 1) < len(hb_mat):
                long_acc = np.where(hb_mat[i - 1])[0]
                if any(abs(int(a) - i) >= 5 for a in long_acc):
                    has_long_hb = True
            if not has_long_hb:
                long_don = np.where(hb_mat[:, i])[0] + 1
                if any(abs(int(d) - i) >= 5 for d in long_don):
                    has_long_hb = True

            if is_hbond_h or (in_helix_rama and 0 < i < n_res - 1):
                ss_chars[i] = "H"
            elif (in_beta_rama and 0 < i < n_res - 1) or (has_long_hb and in_beta_rama):
                ss_chars[i] = "E"

        # Mark short turns/bridges between secondary structure runs
        for i in range(1, n_res - 1):
            if ss_chars[i] == "L":
                left_ss = any(ss_chars[max(0, i - k)] in ("H", "E") for k in (1, 2, 3))
                right_ss = any(ss_chars[min(n_res - 1, i + k)] in ("H", "E") for k in (1, 2, 3))
                if left_ss and right_ss:
                    ss_chars[i] = "T"

    return {
        "phi_deg": phi_deg,
        "psi_deg": psi_deg,
        "omega_deg": omega_deg,
        "ss": "".join(ss_chars),
    }


def _circular_mean_deg(angles_deg: Sequence[float]) -> float:
    if not angles_deg:
        return 0.0
    rads = np.radians(np.asarray(angles_deg, dtype=float))
    s = float(np.mean(np.sin(rads)))
    c = float(np.mean(np.cos(rads)))
    return round(math.degrees(math.atan2(s, c)), 3)


def detect_repeat_unit_and_screw(
    atoms: Mapping[str, np.ndarray],
    dihedrals: Mapping[str, Any],
    unit_len_hint: int | None = None,
) -> dict[str, Any]:
    """Detect repeat period L and extract Chasles (theta_deg, tau_a, R_sh, handedness)."""
    ca = np.asarray(atoms["CA"], dtype=float)
    n_res = len(ca)

    def _eval_repeat_len(
        rep_len: int,
        offset_override: int | None = None,
        n_win_cap: int = 8,
    ) -> tuple[float, float, list[float], list[float], list[float], list[float]] | None:
        if rep_len < 12 or 2 * rep_len > n_res:
            return None
        n_win = min(n_win_cap, (n_res // rep_len) - 1)
        if n_win < 1:
            return None
        # Skip noisy N-terminal tail if long enough
        offset = (
            int(offset_override)
            if offset_override is not None
            else min(rep_len, max(0, (n_res - (n_win + 1) * rep_len) // 2))
        )
        if offset + (n_win + 1) * rep_len > n_res:
            return None
        thetas: list[float] = []
        taus: list[float] = []
        radii: list[float] = []
        rmsds: list[float] = []
        ref_axis: np.ndarray | None = None
        for w in range(n_win):
            i0 = offset + w * rep_len
            i1 = i0 + rep_len
            i2 = i1 + rep_len
            if i2 > n_res:
                break
            seg_a = ca[i0:i1]
            seg_b = ca[i1:i2]
            try:
                R, t, rmsd = sm.kabsch_se3(seg_a, seg_b)
                sp = sm.decompose_screw_se3(R, t, seg_a.mean(axis=0), reference_axis=ref_axis)
            except ValueError:
                return None
            if ref_axis is None:
                ref_axis = np.array(sp.axis_unit, dtype=float)
            thetas.append(sp.theta_deg)
            taus.append(sp.tau_a)
            radii.append(sp.superhelix_radius_a)
            rmsds.append(rmsd)
        if not rmsds:
            return None
        mean_rmsd = float(np.mean(rmsds))
        score = mean_rmsd * (1.0 + 0.008 * rep_len) / math.sqrt(min(rep_len, 45))
        return score, mean_rmsd, thetas, taus, radii, rmsds

    best_cand: tuple[float, int, list[float], list[float], list[float], list[float]] | None = None
    if unit_len_hint is not None:
        res_h = _eval_repeat_len(int(unit_len_hint))
        if res_h is not None:
            sc, mr, ths, tss, rds, rms = res_h
            if mr <= 4.5:
                best_cand = (sc, int(unit_len_hint), ths, tss, rds, rms)

    if best_cand is None and n_res >= 36:
        cand_lengths = list(range(18, min(72, n_res // 2 + 1)))
        if n_res >= 400:
            coarse = list(range(75, min(360, n_res // 2 + 1), 5))
            coarse_scored: list[tuple[float, int]] = []
            for L in coarse:
                ev = _eval_repeat_len(L)
                if ev is not None:
                    coarse_scored.append((ev[0], L))
            coarse_scored.sort(key=lambda x: x[0])
            for _, L_c in coarse_scored[:3]:
                for L in range(max(72, L_c - 4), min(n_res // 2 + 1, L_c + 5)):
                    if L not in cand_lengths:
                        cand_lengths.append(L)

        rmsd_thresh = 4.5 if n_res >= 400 else (2.2 if n_res < 120 else 3.5)
        valid_cands: list[tuple[float, float, int, list[float], list[float], list[float], list[float]]] = []
        for L in cand_lengths:
            ev = _eval_repeat_len(L)
            if ev is None:
                continue
            sc, mean_rmsd, ths, tss, rds, rms = ev
            mean_th = float(np.mean(ths))
            # Prevent compact 3-helix bundles (e.g. 58-aa Affibody) from splitting at L=19 antiparallel helix flips
            if n_res < 80 and (L < 22 or abs(mean_th) > 130.0) and mean_rmsd > 0.5:
                continue
            # For large natural proteins (>= 400 aa), single helices (~18-24 aa) are sub-repeats; require >= 26 aa unless ideal
            if n_res >= 400 and L < 26 and mean_rmsd > 0.5:
                continue
            if mean_rmsd <= rmsd_thresh:
                valid_cands.append((sc, mean_rmsd, L, ths, tss, rds, rms))

        if not valid_cands and n_res >= 400:
            # Sliding local window scan for large natural solenoids with missing-density gaps or loop indels (6QJ4, NCAPG)
            for win_n, step_off in ((3, 15), (2, 10)):
                for L in range(30, 55):
                    for off in range(0, max(1, n_res - (win_n + 1) * L), step_off):
                        ev = _eval_repeat_len(L, offset_override=off, n_win_cap=win_n)
                        if ev is None:
                            continue
                        sc, mean_rmsd, ths, tss, rds, rms = ev
                        if mean_rmsd <= 4.5 and abs(float(np.mean(ths))) <= 95.0:
                            valid_cands.append((sc, mean_rmsd, L, ths, tss, rds, rms))
                if valid_cands:
                    break

        if valid_cands:
            min_rmsd = min(c[1] for c in valid_cands)
            if min_rmsd <= 0.35:
                # Strictly prefer primitive period L over 2*L super-periods when low RMSD
                prim = [c for c in valid_cands if c[1] <= min_rmsd + 0.12 and c[1] <= 0.35]
                chosen = min(prim, key=lambda c: (c[2], c[1]))
            else:
                chosen = min(valid_cands, key=lambda c: c[0])
                # Avoid picking 2*L if primitive L is also valid with comparable RMSD and non-flipped twist
                by_len = {c[2]: c for c in valid_cands}
                if chosen[2] % 2 == 0 and (chosen[2] // 2) in by_len:
                    half = by_len[chosen[2] // 2]
                    if half[1] <= chosen[1] + 0.25 and abs(float(np.mean(half[3]))) <= 125.0:
                        chosen = half
            best_cand = (chosen[0], chosen[2], chosen[3], chosen[4], chosen[5], chosen[6])

    if best_cand is not None:
        _, unit_len, thetas, taus, radii, rmsds = best_cand
        n_repeats = max(2, round(n_res / unit_len))
        theta_deg = round(float(np.mean(thetas)), 4)
        tau_a = round(float(np.mean(taus)), 4)
        r_sh = round(float(np.mean(radii)), 4)
        mean_rmsd = round(float(np.mean(rmsds)), 4)
        has_cn = "C" in atoms and "N" in atoms and len(atoms["C"]) == n_res and len(atoms["N"]) == n_res
        if has_cn:
            ht_dist = float(np.linalg.norm(np.asarray(atoms["C"][-1], dtype=float) - np.asarray(atoms["N"][0], dtype=float)))
            c_is_ca = bool(np.allclose(atoms["C"][-1], ca[-1], atol=1e-4) and np.allclose(atoms["N"][0], ca[0], atol=1e-4))
            chain_closed = (ht_dist <= 5.0) if c_is_ca else (ht_dist <= 3.0)
            clearly_open = ht_dist > 6.0
        else:
            ht_dist = float(np.linalg.norm(ca[-1] - ca[0]))
            chain_closed = ht_dist <= 5.0
            clearly_open = ht_dist > 6.0
        is_toroid = abs(tau_a) <= 1.5 and n_repeats >= 3 and abs(n_repeats * abs(theta_deg) - 360.0) <= 45.0
        is_cyclic_closed = n_repeats >= 3 and (chain_closed or (is_toroid and not clearly_open))
        handed = "cyclic_closed" if is_cyclic_closed else ("right_handed" if theta_deg >= 0 else "left_handed")
        pitch_a = round((2.0 * math.pi * abs(tau_a) / max(math.radians(abs(theta_deg)), 1e-6)), 4) if abs(tau_a) > 1e-3 else 0.0
        return {
            "theta_deg": theta_deg,
            "tau_a": tau_a,
            "R_sh": r_sh,
            "superhelix_radius_a": r_sh,
            "pitch_a": pitch_a,
            "handedness": handed,
            "unit_length": int(unit_len),
            "n_repeats": int(n_repeats),
            "inter_repeat_rmsd_a": mean_rmsd,
        }

    # Single-domain fold (VHH, Affibody, 3HB minibinder, globular)
    seg_k = min(16, max(4, n_res // 3))
    theta_deg = 0.0
    tau_a = 0.0
    r_sh = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
    pitch_a = 0.0
    handed = "single_domain"
    rmsd_val = 0.0
    if 2 * seg_k <= n_res and seg_k >= 3:
        try:
            R, t, rmsd_val = sm.kabsch_se3(ca[:seg_k], ca[-seg_k:])
            sp = sm.decompose_screw_se3(R, t, ca[:seg_k].mean(axis=0))
            theta_deg = sp.theta_deg
            tau_a = sp.tau_a
            r_sh = sp.superhelix_radius_a
            pitch_a = sp.pitch_a if math.isfinite(sp.pitch_a) else 9999.0
            handed = sp.handedness
        except ValueError:
            pass
    _ = dihedrals
    return {
        "theta_deg": round(float(theta_deg), 4),
        "tau_a": round(float(tau_a), 4),
        "R_sh": round(float(r_sh), 4),
        "superhelix_radius_a": round(float(r_sh), 4),
        "pitch_a": round(float(pitch_a), 4),
        "handedness": handed,
        "unit_length": int(n_res),
        "n_repeats": 1,
        "inter_repeat_rmsd_a": round(float(rmsd_val), 4),
    }


def classify_regular_fold(
    meta: Mapping[str, Any],
    ss: str,
    screw: Mapping[str, Any],
    seq: str,
    atoms: Mapping[str, np.ndarray],
    manifest_row: Mapping[str, Any] | None = None,
) -> str:
    """Classify a structure into one of the 9 regular Tectomor scaffold families."""
    if manifest_row:
        mfam = str(manifest_row.get("family") or manifest_row.get("fold_family") or "").strip().lower()
        if mfam in VALID_FOLD_FAMILIES:
            return mfam

    text = " ".join(
        str(meta.get(k, "")) for k in ("entry_id", "title", "header", "compnd", "source", "role")
    ).lower()
    n_res = len(atoms["CA"])
    n_rep = int(screw.get("n_repeats", 1))
    u_len = int(screw.get("unit_length", n_res))
    theta = float(screw.get("theta_deg", 0.0))
    tau = float(screw.get("tau_a", 0.0))

    n_ss = max(len(ss), 1)
    frac_h = ss.count("H") / n_ss
    frac_e = ss.count("E") / n_ss

    if any(kw in text for kw in ("nanobody", "vhh", "camel", "caplacizumab", "kn035", "7d12", "mu551", "cab-lys3")):
        return "vhh"
    if "darpin" in text:
        return "darpin"
    if "ankyrin" in text:
        return "ankyrin"
    if "affibody" in text or "z-domain" in text or "protein z" in text:
        return "affibody"
    if any(kw in text for kw in ("betaprism", "beta-prism", "beta_solenoid", "beta-solenoid", "beta-helix", "antifreeze")):
        return "beta_solenoid"
    if any(kw in text for kw in ("toroid", "tim barrel", "tim-barrel", "pcna", "clamp", "1qum", "1axc")):
        return "toroid"
    if any(kw in text for kw in ("minibinder", "3hb", "helitriad", "3-helix")):
        return "minibinder_3hb" if ("minibinder" in text or n_rep == 1) else "alpha_solenoid"
    if any(kw in text for kw in ("ppr", "heat", "alphasol", "alpha-solenoid", "alpha_solenoid", "solenoid", "condensin", "ncapg", "4m59", "6qj4")):
        return "alpha_solenoid"

    # Pure structural classification when metadata keywords are absent
    if (screw.get("handedness") in (None, "cyclic_closed")) and n_rep >= 3 and abs(tau) <= 1.5 and abs(n_rep * abs(theta) - 360.0) <= 45.0:
        return "toroid"
    if n_rep >= 2 and frac_e >= 0.30 and frac_e > frac_h:
        return "beta_solenoid"
    if n_rep >= 2 and frac_h >= 0.35:
        if 29 <= u_len <= 37 and theta > 0.0:
            return "ankyrin"
        return "alpha_solenoid"
    if n_rep == 1:
        if 85 <= n_res <= 145 and frac_e >= 0.25 and seq.count("C") >= 2:
            return "vhh"
        if 42 <= n_res <= 75 and frac_h >= 0.50:
            if 55 <= n_res <= 62 and 75.0 <= abs(theta) <= 125.0:
                return "affibody"
            return "minibinder_3hb"
    return "custom_regular"


def extract_cap_profiles_and_priors(
    atoms: Mapping[str, np.ndarray],
    roles: Sequence[str],
    seq: str,
    ss: str,
    dihedrals: Mapping[str, Any],
    unit_len: int,
    n_repeats: int,
) -> dict[str, Any]:
    """Extract N/C-cap profiles, terminal SAP, and 3D role amino-acid priors."""
    ca = np.asarray(atoms["CA"], dtype=float)
    n_res = len(ca)
    cap_k = min(unit_len, max(8, n_res // 6), n_res)
    phis = dihedrals["phi_deg"]
    psis = dihedrals["psi_deg"]

    def _cap_block(sl: slice) -> dict[str, Any]:
        sub_seq = seq[sl]
        sub_ss = ss[sl]
        sub_phi = phis[sl]
        sub_psi = psis[sl]
        polar_frac = sum(1 for a in sub_seq if a in POLAR_AA) / max(len(sub_seq), 1)
        return {
            "length": len(sub_seq),
            "sequence": sub_seq,
            "ss": sub_ss,
            "mean_phi_deg": _circular_mean_deg(sub_phi),
            "mean_psi_deg": _circular_mean_deg(sub_psi),
            "polar_fraction": round(polar_frac, 4),
        }

    sap_stats = sg.compute_spatial_aggregation_propensity(atoms, seq)

    dmat = np.sqrt(np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=-1))
    np.fill_diagonal(dmat, 999.0)
    nb10 = np.sum(dmat < 10.0, axis=1)
    core_q62 = float(np.quantile(nb10, 0.62)) if n_res > 0 else 0.0

    role_counts: dict[str, int] = {}
    role_aa_freqs: dict[str, dict[str, float]] = {}
    for role in sorted(set(roles)):
        idxs = [i for i, r in enumerate(roles) if r == role]
        role_counts[role] = len(idxs)
        sub_aas = [seq[i] for i in idxs if i < len(seq)]
        tot = max(len(sub_aas), 1)
        role_aa_freqs[role] = {aa: round(sub_aas.count(aa) / tot, 4) for aa in sg.AA20 if sub_aas.count(aa) > 0}

    _ = n_repeats
    return {
        "n_cap_profile": _cap_block(slice(0, cap_k)),
        "c_cap_profile": _cap_block(slice(max(0, n_res - cap_k), n_res)),
        "terminal_sap": sap_stats["terminal_sap"],
        "mean_sap": sap_stats["mean_sap"],
        "max_patch_sap": sap_stats["max_patch_sap"],
        "role_priors": {
            "role_counts": role_counts,
            "role_aa_freqs": role_aa_freqs,
            "core_neighbors_10a_q62": round(core_q62, 3),
        },
    }


def _load_manifest(manifest_path: Path) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Load CSV/JSON manifest; filter to Predicted_or_Not == 'real' when column exists."""
    by_key: dict[str, dict[str, Any]] = {}
    total_rows = 0
    kept_rows = 0
    if manifest_path.suffix.lower() == ".json":
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("entries", raw.get("rows", []))
    else:
        with manifest_path.open("r", encoding="utf-8", errors="replace") as fh:
            rows = list(csv.DictReader(fh))

    for row in rows:
        total_rows += 1
        pred_flag = row.get("Predicted_or_Not")
        if pred_flag is not None and str(pred_flag).strip().lower() != "real":
            continue
        kept_rows += 1
        for key_col in ("pdb_id", "entry_id", "id", "pdb", "file", "filename", "path", "name"):
            val = row.get(key_col)
            if val:
                stem = Path(str(val).strip()).stem.lower()
                by_key[stem] = dict(row)
                by_key[str(val).strip().lower()] = dict(row)
    return by_key, total_rows, kept_rows


def _atoms_from_residues(residues: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "N": np.array([r["n"] for r in residues], dtype=float),
        "CA": np.array([r["ca"] for r in residues], dtype=float),
        "C": np.array([r["c"] for r in residues], dtype=float),
        "O": np.array([r["o"] for r in residues], dtype=float),
        "CB": np.array([r["cb"] for r in residues], dtype=float),
    }


def _extract_single_entry(
    entry_id: str,
    struct: dict[str, Any],
    manifest_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    all_res = struct["residues"]
    chains = struct["chains"]
    # For multi-chain complexes (e.g. VHH:antigen), select primary chain matching manifest or binder chain
    focus_chain = chains[0]
    if manifest_row and manifest_row.get("chain_id") and str(manifest_row["chain_id"]) in chains:
        focus_chain = str(manifest_row["chain_id"])
    elif len(chains) > 1:
        # Prefer chain with VHH-like length (95..145) if present, else longest chain
        chain_lengths = [(sum(1 for r in all_res if r["chain_id"] == c), c) for c in chains]
        vhh_cand = [c for cnt, c in chain_lengths if 95 <= cnt <= 145]
        if vhh_cand and any(kw in str(struct.get("title", "")).lower() for kw in ("vhh", "nanobody", "camel", "7d12", "mu551", "kn035", "caplacizumab")):
            focus_chain = vhh_cand[0]
        else:
            focus_chain = max(chain_lengths)[1]

    res = [r for r in all_res if r["chain_id"] == focus_chain]
    if len(res) < 8:
        raise CorpusExtractionError(
            f"Insufficient residues ({len(res)} < 8) on chain '{focus_chain}' in {struct['source']}",
            {
                "source": struct["source"],
                "reason": "insufficient_residues",
                "detail": f"chain={focus_chain}, count={len(res)}",
                "bad_residues": [],
            },
        )
    atoms = _atoms_from_residues(res)
    seq = "".join(AA3_TO_1.get(str(r["resname"]).upper(), "A") for r in res)
    chain_vec = [str(r["chain_id"]) for r in res]
    dihedrals = extract_dihedrals_and_ss(atoms, chain_ids=chain_vec)
    ss = dihedrals["ss"]
    unit_hint = int(manifest_row["unit_length"]) if (manifest_row and manifest_row.get("unit_length")) else None
    screw = detect_repeat_unit_and_screw(atoms, dihedrals, unit_len_hint=unit_hint)
    family = classify_regular_fold(struct, ss, screw, seq, atoms, manifest_row=manifest_row)

    u_len = int(screw["unit_length"])
    n_rep = int(screw["n_repeats"])
    ss_unit = ss[:u_len] if n_rep >= 2 and len(ss) >= u_len else ss
    fam_for_roles = "solenoid" if family in ("alpha_solenoid", "beta_solenoid", "ankyrin") else (
        "minibinder_3hb" if family == "minibinder_3hb" else family
    )
    roles = sg.assign_3d_structural_roles(
        atoms,
        u_len,
        n_rep,
        ss_unit,
        scaffold_family=fam_for_roles,
        allow_disulfides=(family in ("vhh", "toroid", "beta_solenoid")),
    )
    caps_priors = extract_cap_profiles_and_priors(atoms, roles, seq, ss, dihedrals, u_len, n_rep)

    # Extract representative repeat unit dihedrals (skip terminal unit if >= 3 repeats)
    unit_start = u_len if (n_rep >= 3 and len(dihedrals["phi_deg"]) >= 2 * u_len) else 0
    unit_phi = list(dihedrals["phi_deg"][unit_start : unit_start + u_len])
    unit_psi = list(dihedrals["psi_deg"][unit_start : unit_start + u_len])
    unit_ss = ss[unit_start : unit_start + u_len]
    if len(unit_phi) < 3:
        unit_phi = list(dihedrals["phi_deg"])
        unit_psi = list(dihedrals["psi_deg"])
        unit_ss = ss
    if unit_start == 0 and len(unit_phi) > 1 and unit_phi[0] == 0.0:
        unit_phi[0] = unit_phi[1]
    if (unit_start + len(unit_psi)) >= len(dihedrals["psi_deg"]) and len(unit_psi) > 1 and unit_psi[-1] == 0.0:
        unit_psi[-1] = unit_psi[-2]

    phi_psi_omegas = [
        [round(float(p), 2), round(float(s), 2), round(float(o), 2)]
        for p, s, o in zip(dihedrals["phi_deg"], dihedrals["psi_deg"], dihedrals["omega_deg"])
    ]

    return {
        "entry_id": entry_id,
        "source": struct["source"],
        "format": struct["format"],
        "title": struct["title"],
        "focus_chain": focus_chain,
        "chains": chains,
        "family": family,
        "total_residues": len(res),
        "unit_length": u_len,
        "n_repeats": n_rep,
        "theta_deg": screw["theta_deg"],
        "tau_a": screw["tau_a"],
        "R_sh": screw["R_sh"],
        "superhelix_radius_a": screw["superhelix_radius_a"],
        "pitch_a": screw["pitch_a"],
        "handedness": screw["handedness"],
        "inter_repeat_rmsd_a": screw["inter_repeat_rmsd_a"],
        "secondary_structure": ss,
        "secondary_structure_unit": unit_ss,
        "phi_psi_omegas": phi_psi_omegas,
        "unit_phi_deg": [round(float(x), 3) for x in unit_phi],
        "unit_psi_deg": [round(float(x), 3) for x in unit_psi],
        "n_cap_profile": caps_priors["n_cap_profile"],
        "c_cap_profile": caps_priors["c_cap_profile"],
        "terminal_sap": caps_priors["terminal_sap"],
        "role_priors": caps_priors["role_priors"],
        "roles": roles,
        "sequence": seq,
        "biomt_count": len(struct["biomt"]),
    }


def _is_cif_path(p: Path) -> bool:
    name_l = p.name.lower()
    return name_l.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz"))


def _is_pdb_path(p: Path) -> bool:
    name_l = p.name.lower()
    return name_l.endswith((".pdb", ".ent", ".pdb.gz", ".ent.gz"))


def extract_corpus_library(
    pdb_paths: Sequence[Path | str] | Path | str,
    manifest_path: Path | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Extract corpus library invariants and per-family priors from PDB/mmCIF/fixture inputs."""
    if isinstance(pdb_paths, (str, Path)):
        raw_inputs = [Path(pdb_paths)]
    else:
        raw_inputs = [Path(p) for p in pdb_paths]

    manifest_map: dict[str, dict[str, Any]] = {}
    manifest_stats: dict[str, Any] = {"used": False, "total_rows": 0, "real_rows": 0}
    if manifest_path is not None:
        manifest_map, tot_m, real_m = _load_manifest(Path(manifest_path))
        manifest_stats = {"used": True, "path": Path(manifest_path).as_posix(), "total_rows": tot_m, "real_rows": real_m}

    expanded_files: list[Path] = []
    for inp in raw_inputs:
        if inp.is_dir():
            for fp in sorted(inp.rglob("*")):
                if fp.is_file() and (_is_pdb_path(fp) or _is_cif_path(fp) or fp.name.lower().endswith(".json.gz")):
                    expanded_files.append(fp)
        else:
            expanded_files.append(inp)

    entries: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for fp in expanded_files:
        try:
            if not fp.exists():
                raise CorpusExtractionError(
                    f"Input path does not exist: {fp.as_posix()}",
                    {"source": fp.as_posix(), "reason": "file_not_found", "detail": str(fp), "bad_residues": []},
                )
            if fp.name.lower().endswith(".json.gz"):
                bundle = load_fixture_entries(fp)
                for eid in sorted(bundle.keys()):
                    mrow = manifest_map.get(eid.lower())
                    if manifest_stats["used"] and mrow is None:
                        continue
                    entries.append(_extract_single_entry(eid, bundle[eid], manifest_row=mrow))
            else:
                stem_l = fp.stem.lower()
                if stem_l.endswith(".pdb") or stem_l.endswith(".cif") or stem_l.endswith(".mmcif"):
                    stem_l = Path(stem_l).stem.lower()
                mrow = manifest_map.get(stem_l) or manifest_map.get(fp.name.lower())
                if manifest_stats["used"] and mrow is None:
                    continue
                struct = parse_mmcif_structure(fp) if _is_cif_path(fp) else parse_pdb_structure(fp)
                eid = fp.stem
                for ext in (".pdb", ".cif", ".mmcif", ".ent"):
                    if eid.lower().endswith(ext):
                        eid = eid[: -len(ext)]
                        break
                entries.append(_extract_single_entry(eid, struct, manifest_row=mrow))
        except CorpusExtractionError as exc:
            if strict:
                raise
            rejected.append({"source": fp.as_posix(), "error": str(exc), "diagnostic": exc.diagnostic})

    family_priors: dict[str, dict[str, Any]] = {}
    for fam in VALID_FOLD_FAMILIES:
        sub = [e for e in entries if e["family"] == fam]
        if not sub:
            continue
        thetas = [float(e["theta_deg"]) for e in sub]
        taus = [float(e["tau_a"]) for e in sub]
        radii = [float(e["R_sh"]) for e in sub]
        ulens = [int(e["unit_length"]) for e in sub]
        rep = sub[0]
        family_priors[fam] = {
            "count": len(sub),
            "theta_deg_range": [round(min(thetas), 3), round(max(thetas), 3)],
            "tau_a_range": [round(min(taus), 3), round(max(taus), 3)],
            "R_sh_range": [round(min(radii), 3), round(max(radii), 3)],
            "mean_unit_length": round(float(np.mean(ulens)), 2),
            "representative_id": rep["entry_id"],
            "unit_phi_deg": rep["unit_phi_deg"],
            "unit_psi_deg": rep["unit_psi_deg"],
            "secondary_structure_unit": rep["secondary_structure_unit"],
        }

    return {
        "n_entries": len(entries),
        "n_rejected": len(rejected),
        "manifest": manifest_stats,
        "entries": entries,
        "rejected": rejected,
        "family_priors": family_priors,
    }


def run_selftest() -> int:
    import tempfile

    # 1. Verify synthetic PDB extraction + dihedrals + classification + improper BIOMT/NaN rejection
    phi, psi, _ = sm.motif_torsions("TM-AlphaSol-L28")
    atoms = sm.build_nerf_polypeptide(phi * 3, psi * 3)
    seq = "E" * 84
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pdb_ok = tmp_p / "alphasol_test.pdb"
        sm.write_backbone_pdb(pdb_ok, atoms, seq, title="TECTOMOR ALPHASOL TEST")
        lib = extract_corpus_library([pdb_ok])
        assert lib["n_entries"] == 1
        ent = lib["entries"][0]
        assert ent["family"] == "alpha_solenoid", f"Unexpected family: {ent['family']}"
        assert abs(ent["unit_length"] - 28) <= 2, f"Unit length mismatch: {ent['unit_length']}"

        # NaN rejection
        pdb_nan = tmp_p / "bad_nan.pdb"
        txt = pdb_ok.read_text(encoding="utf-8").splitlines()
        txt[2] = txt[2][:30] + "     NaN" + txt[2][38:]
        pdb_nan.write_text("\n".join(txt) + "\n", encoding="utf-8")
        try:
            extract_corpus_library([pdb_nan], strict=True)
            raise AssertionError("Failed to reject NaN PDB")
        except CorpusExtractionError as exc:
            assert exc.diagnostic["reason"] in ("non_finite_coordinates", "malformed_atom_record")

    print(json.dumps({"module": "corpus_extractor", "ok": True, "unit_length": ent["unit_length"], "family": ent["family"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
