#!/usr/bin/env python3
"""Remote single-session ProteinMPNN + SolubleMPNN worker for IBM GPU runs.

Compares Tectomor role-grammar masks (`--fixed-positions` / `--omit-aa-jsonl` /
`--masks`) against `unconstrained_baseline`, selects top-k sequences by
ascending NLL (`score=`, never `global_score=`), and scans developability
liabilities (`N-X-[ST]`, `NG/NS`, `DG/DS`, odd `Cys`, paratope Glycine Trap).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

# Regex guards matching DOI:10.3390/ijms26199262/tools/select_sequences.py
SAMPLE_RE = re.compile(r"\bsample=")
SCORE_RE = re.compile(r"\bscore=([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)")
NGLYC_RE = re.compile(r"(?=(N[^P][ST]))")

BENCHMARK_SCAFFOLDS: tuple[str, ...] = (
    "TM-AlphaSol-L28",
    "TM-BetaPrism-Cap24",
    "TM-HeliTriad-39",
    "TM-Toroid-C6",
    "DARPin-Ankyrin-33",
    "Affibody-3HB-58",
    "TM-VHH-IgV",
    "8E8Z_VHH_H",
)


def parse_mpnn_fasta_samples(fasta_path: Path) -> list[tuple[float, str, str]]:
    """Parse sampled records from ProteinMPNN FASTA -> [(nll_score, seq, header)]."""
    records: list[tuple[float, str, str]] = []
    header: str | None = None
    chunks: list[str] = []

    def _flush() -> None:
        if header is None or not SAMPLE_RE.search(header):
            return
        m = SCORE_RE.search(header)
        if m is None:
            return
        seq = "".join(chunks).strip()
        if seq:
            records.append((float(m.group(1)), seq, header))

    with fasta_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith(">"):
                _flush()
                header = line
                chunks = []
            elif line:
                chunks.append(line)
    _flush()
    return records


def select_top_k_ascending_nll(
    records: list[tuple[float, str, str]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Select top-k unique sequences ordered by ascending NLL (`score=`)."""
    ordered = sorted(records, key=lambda r: r[0])
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for score, seq, hdr in ordered:
        if seq in seen:
            continue
        seen.add(seq)
        chosen.append(
            {
                "rank": len(chosen) + 1,
                "nll_score": float(score),
                "sequence": seq,
                "header": hdr,
            }
        )
        if len(chosen) >= top_k:
            break
    return chosen


def scan_liabilities(seq: str, paratope_indices_0based: list[int] | None = None) -> dict[str, Any]:
    """Scan N-glycosylation, deamidation, isomerization, odd Cys, and paratope Gly rate."""
    nglyc = [m.start() for m in NGLYC_RE.finditer(seq)]
    deam = [i for i in range(len(seq) - 1) if seq[i : i + 2] in ("NG", "NS")]
    isom = [i for i in range(len(seq) - 1) if seq[i : i + 2] in ("DG", "DS")]
    cys_count = seq.count("C")
    odd_cys = cys_count % 2
    if paratope_indices_0based:
        para_aa = [seq[i] for i in paratope_indices_0based if 0 <= i < len(seq)]
        para_gly_rate = (para_aa.count("G") / len(para_aa)) if para_aa else 0.0
    else:
        para_gly_rate = seq.count("G") / max(len(seq), 1)
    total = len(nglyc) + len(deam) + len(isom) + odd_cys
    return {
        "n_glyc_count": len(nglyc),
        "deamidation_count": len(deam),
        "isomerization_count": len(isom),
        "cys_count": cys_count,
        "odd_cys": bool(odd_cys),
        "paratope_gly_rate": round(float(para_gly_rate), 4),
        "total_liabilities": int(total),
    }


def _merge_jsonl_dir(
    masks_dir: Path,
    suffix: str,
    out_file: Path,
    scaffolds: list[Path],
) -> Path | None:
    """Merge per-scaffold JSONL files into one single-session batch JSONL."""
    lines: list[str] = []
    if suffix == "_parsed_chains.jsonl":
        for fp in sorted(masks_dir.glob(f"*{suffix}")):
            txt = fp.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                lines.extend(txt.splitlines())
        if not lines:
            return None
        out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_file

    merged: dict[str, Any] = {}
    for fp in sorted(masks_dir.glob(f"*{suffix}")):
        for raw in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if raw:
                merged.update(json.loads(raw))
    if not merged and scaffolds:
        return None
    out_file.write_text(json.dumps(merged, sort_keys=True) + "\n", encoding="utf-8")
    return out_file


def _load_paratope_indices(masks_dir: Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for fp in sorted(masks_dir.glob("*_roles.json")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        name = str(data.get("pdb_name") or fp.stem.replace("_roles", ""))
        roles = data.get("roles", [])
        out[name] = [i for i, r in enumerate(roles) if r == "paratope"]
    return out


def build_mpnn_commands(
    mpnn_dir: Path,
    parsed_jsonl: Path,
    out_folder: Path,
    mode: str,
    fixed_jsonl: Path | None,
    omit_jsonl: Path | None,
    num_seqs: int,
    temp: float,
    batch_size: int,
    seed: int,
    omit_aa: str = "",
    python_bin: str = sys.executable,
) -> list[str]:
    cmd = [
        python_bin,
        str(mpnn_dir / "protein_mpnn_run.py"),
        "--jsonl_path",
        str(parsed_jsonl),
        "--out_folder",
        str(out_folder),
        "--num_seq_per_target",
        str(num_seqs),
        "--sampling_temp",
        str(temp),
        "--batch_size",
        str(batch_size),
        "--seed",
        str(seed),
        "--model_name",
        "v_48_020",
    ]
    if mode in ("tectomor_vanilla", "tectomor_soluble"):
        if fixed_jsonl and fixed_jsonl.is_file():
            cmd.extend(["--fixed_positions_jsonl", str(fixed_jsonl)])
        if omit_jsonl and omit_jsonl.is_file():
            cmd.extend(["--omit_AA_jsonl", str(omit_jsonl)])
        elif omit_aa:
            cmd.extend(["--omit_AAs", omit_aa])
    if mode == "tectomor_soluble":
        cmd.append("--use_soluble_model")
    return cmd


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaff_dir = Path(args.scaffolds_dir)
    masks_dir = Path(args.masks) if args.masks else Path(args.masks_dir)
    mpnn_dir = Path(args.mpnn_dir)

    scaffolds = sorted(scaff_dir.glob("*.pdb")) if scaff_dir.is_dir() else []
    modes = (
        ["unconstrained_baseline", "tectomor_vanilla", "tectomor_soluble"]
        if args.mode == "all"
        else [args.mode]
    )

    batch_dir = out_dir / "batch_inputs"
    batch_dir.mkdir(parents=True, exist_ok=True)
    parsed_jsonl = _merge_jsonl_dir(masks_dir, "_parsed_chains.jsonl", batch_dir / "parsed_chains.jsonl", scaffolds)
    fixed_jsonl = _merge_jsonl_dir(masks_dir, "_fixed_positions.jsonl", batch_dir / "fixed_positions.jsonl", scaffolds)
    omit_jsonl = Path(args.omit_aa_jsonl) if args.omit_aa_jsonl else _merge_jsonl_dir(
        masks_dir, "_omit_AA.jsonl", batch_dir / "omit_AA.jsonl", scaffolds
    )
    if parsed_jsonl is None and not args.dry_run:
        parsed_jsonl = batch_dir / "parsed_chains.jsonl"
        subprocess.run(
            [
                sys.executable,
                str(mpnn_dir / "helper_scripts" / "parse_multiple_chains.py"),
                "--input_path",
                str(scaff_dir),
                "--output_path",
                str(parsed_jsonl),
            ],
            check=True,
        )

    paratope_map = _load_paratope_indices(masks_dir) if masks_dir.is_dir() else {}
    planned_cmds: dict[str, list[str]] = {}
    all_rows: list[dict[str, Any]] = []
    selected_dir = out_dir / "selected_fastas"
    selected_dir.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        mode_out = out_dir / mode
        mode_out.mkdir(parents=True, exist_ok=True)
        cmd = build_mpnn_commands(
            mpnn_dir=mpnn_dir,
            parsed_jsonl=parsed_jsonl or (batch_dir / "parsed_chains.jsonl"),
            out_folder=mode_out,
            mode=mode,
            fixed_jsonl=fixed_jsonl,
            omit_jsonl=omit_jsonl,
            num_seqs=args.num_seqs,
            temp=args.temp,
            batch_size=args.batch_size,
            seed=args.seed,
            omit_aa=args.omit_aa,
        )
        planned_cmds[mode] = cmd
        if args.dry_run:
            continue

        subprocess.run(cmd, check=True)
        seqs_dir = mode_out / "seqs"
        for fa_path in sorted(seqs_dir.glob("*.fa")) + sorted(seqs_dir.glob("*.fasta")):
            recs = parse_mpnn_fasta_samples(fa_path)
            top_recs = select_top_k_ascending_nll(recs, top_k=args.top_k)
            stem = fa_path.stem
            p_idx = paratope_map.get(stem)
            for item in top_recs:
                liab = scan_liabilities(item["sequence"], paratope_indices_0based=p_idx)
                fa_out = selected_dir / f"{stem}__{mode}__top{item['rank']}.fa"
                fa_out.write_text(
                    f">{stem}|{mode}|rank={item['rank']}|score={item['nll_score']:.4f}\n{item['sequence']}\n",
                    encoding="utf-8",
                )
                all_rows.append(
                    {
                        "scaffold": stem,
                        "mode": mode,
                        "rank": item["rank"],
                        "nll_score": item["nll_score"],
                        "length": len(item["sequence"]),
                        "paratope_gly_rate": liab["paratope_gly_rate"],
                        "total_liabilities": liab["total_liabilities"],
                        "fasta_path": str(fa_out),
                        "encoder_source": "pretrained_weights",
                        "is_toy_baseline": False,
                    }
                )

    summary = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "seed": int(args.seed),
        "sort_order": "ascending_nll",
        "top_k": int(args.top_k),
        "encoder_source": "pretrained_weights",
        "is_toy_baseline": False,
        "benchmark_cohort": list(BENCHMARK_SCAFFOLDS),
        "scaffolds_discovered": [p.stem for p in scaffolds],
        "modes": modes,
        "commands": {m: " ".join(c) for m, c in planned_cmds.items()},
        "selected_count": len(all_rows),
        "rows": all_rows,
    }
    (out_dir / "mpnn_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if all_rows:
        with (out_dir / "mpnn_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tectomor remote ProteinMPNN / SolubleMPNN single-session worker.")
    p.add_argument("--scaffolds-dir", type=Path, default=Path("data/bundle/scaffolds"))
    p.add_argument("--masks-dir", type=Path, default=Path("data/bundle/mpnn_masks"))
    p.add_argument("--masks", type=Path, default=None, help="Alias for --masks-dir containing Tectomor JSONL masks")
    p.add_argument("--omit-aa", type=str, default="G", help="Fallback --omit_AAs string if --omit-aa-jsonl is absent")
    p.add_argument("--omit-aa-jsonl", type=Path, default=None, help="Explicit ProteinMPNN omit_AA.jsonl path")
    p.add_argument("--out-dir", type=Path, default=Path("data/results/mpnn"))
    p.add_argument("--mpnn-dir", type=Path, default=Path("weights/ProteinMPNN"))
    p.add_argument("--mode", choices=("all", "tectomor_vanilla", "tectomor_soluble", "unconstrained_baseline"), default="all")
    p.add_argument("--num-seqs", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    res = run_worker(args)
    print(json.dumps({"ok": res["ok"], "dry_run": res["dry_run"], "selected_count": res["selected_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
