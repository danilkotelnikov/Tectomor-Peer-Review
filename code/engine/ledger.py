#!/usr/bin/env python3
"""Portable SHA-256 cryptographic provenance ledger for Tectomor.

Stores POSIX paths relative to the Tectomor root so clean-room checkouts verify
identically across Windows, Linux, macOS, and Code Ocean capsules. Replay mode
preserves existing ledger rows unchanged when only wall-clock `elapsed_s` differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

GENESIS_PREV = "0" * 64


def to_posix_rel(path: Path, root: Path) -> str:
    resolved = path.resolve()
    root_res = root.resolve()
    try:
        return resolved.relative_to(root_res).as_posix()
    except ValueError:
        return resolved.as_posix()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_entry_hash(prev_hash: str, payload_without_hash: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload_without_hash.items() if k not in ("hash", "elapsed_s")}
    raw = (prev_hash + canonical_json(body)).encode("utf-8")
    return sha256_bytes(raw)


def read_entries(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(ledger_path, "r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Invalid ledger row at line {line_no}")
            rows.append(obj)
    return rows


def record_step(
    ledger_path: Path,
    root: Path,
    step: str,
    code_paths: Sequence[Path],
    input_paths: Sequence[Path],
    output_paths: Sequence[Path],
    params: Mapping[str, Any],
    elapsed_s: float = 0.0,
    mode: str = "run",
) -> dict[str, Any]:
    existing = read_entries(ledger_path)
    code_map = {to_posix_rel(p, root): sha256_file(p) for p in sorted(code_paths, key=lambda x: to_posix_rel(x, root))}
    in_map = {to_posix_rel(p, root): sha256_file(p) for p in sorted(input_paths, key=lambda x: to_posix_rel(x, root))}
    out_map = {to_posix_rel(p, root): sha256_file(p) for p in sorted(output_paths, key=lambda x: to_posix_rel(x, root))}
    clean_params = {str(k): params[k] for k in sorted(params.keys())}

    if mode == "replay":
        for row in reversed(existing):
            if (
                row.get("step") == step
                and row.get("code") == code_map
                and row.get("inputs") == in_map
                and row.get("outputs") == out_map
                and row.get("params") == clean_params
            ):
                return row

    prev_hash = existing[-1]["hash"] if existing else GENESIS_PREV
    seq = len(existing) + 1
    draft: dict[str, Any] = {
        "seq": seq,
        "step": step,
        "prev": prev_hash,
        "code": code_map,
        "inputs": in_map,
        "outputs": out_map,
        "params": clean_params,
        "elapsed_s": round(float(elapsed_s), 4),
    }
    draft["hash"] = compute_entry_hash(prev_hash, draft)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(draft, sort_keys=True, ensure_ascii=True) + "\n")
    return draft


def verify_ledger(ledger_path: Path, root: Path) -> tuple[int, list[str]]:
    if not ledger_path.exists():
        return 0, [f"Ledger absent: {ledger_path.as_posix()}"]
    rows = read_entries(ledger_path)
    root_res = root.resolve()
    problems: list[str] = []
    prev_hash = GENESIS_PREV
    for idx, row in enumerate(rows, start=1):
        if row.get("seq") != idx:
            problems.append(f"Row {idx}: expected seq={idx}, got {row.get('seq')}")
        if row.get("prev") != prev_hash:
            problems.append(f"Row {idx} ({row.get('step')}): broken prev chain")
        expected_hash = compute_entry_hash(prev_hash, row)
        if row.get("hash") != expected_hash:
            problems.append(f"Row {idx} ({row.get('step')}): entry hash mismatch")
        for kind in ("code", "inputs", "outputs"):
            mapping = row.get(kind, {})
            if not isinstance(mapping, dict):
                problems.append(f"Row {idx}: malformed {kind} map")
                continue
            for rel_posix, digest in mapping.items():
                if ":" in rel_posix or rel_posix.startswith("/"):
                    problems.append(f"Row {idx}: non-portable path {rel_posix}")
                    continue
                full_p = (root_res / Path(rel_posix)).resolve()
                try:
                    full_p.relative_to(root_res)
                except ValueError:
                    problems.append(f"Row {idx}: path escapes root {rel_posix}")
                    continue
                if not full_p.exists():
                    problems.append(f"Row {idx} ({row.get('step')}): missing {kind} file {rel_posix}")
                elif sha256_file(full_p) != digest:
                    problems.append(f"Row {idx} ({row.get('step')}): digest drift in {rel_posix}")
        prev_hash = str(row.get("hash", ""))
    return len(rows), problems


def run_selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        code_f = root / "engine" / "mod.py"
        in_f = root / "fixtures" / "in.json"
        out_f = root / "results" / "out.json"
        led_f = root / "results" / "ledger.jsonl"
        for f, txt in ((code_f, "x = 1\n"), (in_f, '{"a":1}\n'), (out_f, '{"b":2}\n')):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(txt, encoding="utf-8")

        r1 = record_step(led_f, root, "unit", [code_f], [in_f], [out_f], {"seed": 7}, elapsed_s=0.12, mode="run")
        raw_before = led_f.read_text(encoding="utf-8")
        r2 = record_step(led_f, root, "unit", [code_f], [in_f], [out_f], {"seed": 7}, elapsed_s=9.87, mode="replay")
        raw_after = led_f.read_text(encoding="utf-8")
        assert r1["hash"] == r2["hash"], "Replay hash changed despite identical digests"
        assert raw_before == raw_after, "Replay mode modified ledger file when only elapsed_s differed"
        checked, probs = verify_ledger(led_f, root)
        assert checked == 1 and not probs, f"Unexpected verify problems: {probs}"

        out_f.write_text('{"b":999}\n', encoding="utf-8")
        _, probs_drift = verify_ledger(led_f, root)
        assert probs_drift, "Failed to detect output SHA-256 drift"
    print("ledger selftest PASS (chain, POSIX portability, replay invariance, drift detection)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tectomor SHA-256 provenance ledger.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    vp = sub.add_parser("verify")
    vp.add_argument("--ledger", type=Path, required=True)
    vp.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        return run_selftest()
    checked, probs = verify_ledger(args.ledger, args.root)
    print(json.dumps({"ok": not probs, "checked": checked, "problems": probs}, indent=2))
    return 0 if not probs else 1


if __name__ == "__main__":
    raise SystemExit(main())
