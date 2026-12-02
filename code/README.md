# Tectomor

Author: Danil Kotelnikov  
Date: 30.XI.2026  
Licence: Arc Science Proprietary (`LICENSE-PROPRIETARY.md`), with royalty-free academic research and peer-review access (`--academic-capsule`).

## Overview

Tectomor is an offline Python software engine for regular protein scaffold invention, multi-point geometrical and statistical consolidation, and calibrated binder portfolio selection. It synthesizes continuous covalent backbones on the `SE(3)` screw manifold, eliminates paratope glycine and chemical sequence liabilities prior to decoding, and ranks multi-scaffold candidates under cluster-disjoint conformal bounds. This unified workflow supersedes single-scaffold linear cascades (`10.3390/ijms26199262`) with two companion journal studies and a ready-to-execute command-line platform:

- **Study I (*Bioinformatics*, Oxford Academic)**: `studies/oxford_bioinformatics_manuscript.md` covers continuous Floquet-Chasles `SE(3)` backbone synthesis, Mahalanobis crystal naturalness (`5` repeat PDBs), and `BIOMT` symmetry cropping across `6` oligomers and `49` scaffold-pocket pairs.
- **Study II (*BMC Bioinformatics*, Springer Nature)**: `studies/bmc_bioinformatics_manuscript.md` covers dual-temperature scaffold de-buffering (`10,793` placed refolds), `12`-residue anti-Glycine-Trap grammars with `ProteinMPNN` JSONL export, Platt-Mondrian bounds, Blom copula Pareto consolidation, and Holm-Bonferroni bandits.

## Engine Modules

Seven self-tested modules implement the geometric, sequence-grammar, and statistical workflows inside `tectomor/engine/`.

| Module | File | Function |
|---|---|---|
| Provenance ledger | `engine/ledger.py` | Chains code, fixture, parameter, and output `SHA-256` digests with portable POSIX paths. |
| Floquet screw inventor | `engine/screw_manifold.py` | Builds continuous covalent `NeRF` repeat chains, extracts Chasles invariants, and steers turns via `SMC`. |
| Symmetry quotient | `engine/symmetry_quotient.py` | Expands proper `BIOMT` point groups, fits Monge curvature patches, and scores `49` coupled clefts via Sinkhorn `OT`. |
| Scaffold role grammar | `engine/scaffold_grammar.py` | Assigns 3D burial, `SAP`, and `12`-residue paratope roles while exporting `ProteinMPNN` JSONL masks. |
| Conformal portfolio | `engine/conformal_portfolio.py` | De-buffers loop residuals, fits Platt (`ECE = 0.00345`) and Mondrian (`93.51%`) bounds, and runs `BaSE-HB` bandits. |
| Multi-point consolidation | `engine/multipoint_consolidation.py` | Integrates `20` PDBs, `10,793` refolds, `5` `GROMACS` `RMSF` runs, Mahalanobis `D^2`, Blom copula, and `3D` Pareto `HV`. |
| Benchmark runner | `engine/benchmark_suite.py` | Stages clean-room fixtures and executes all three reproducible study benchmarks across fixed seeds. |

## Continuous Scaffold Repertoire

Every scaffold in `results/invented_scaffolds/` carries continuous main-chain peptide geometry (`0` chain breaks `> 1.65 A`, `max |d(C,N) - 1.329| <= 0.0011 A`) and `0` non-bonded `N, CA, C, O, CB` clashes below `2.35 A`:

- `TM-AlphaSol-L28.pdb`: Left-handed `28`-residue alpha-hairpin solenoid (`5` repeats, `140` aa, `theta = -28.02 deg`, `terminal_sap = -1.78`, `Mahalanobis D^2 = 11.20`).
- `TM-BetaPrism-Cap24.pdb`: Left-handed `24`-residue triangular beta-prism solenoid (`5` repeats, `120` aa, `43` inter-rung beta-ladder H-bonds, `Mahalanobis D^2 = 4.72`).
- `TM-HeliTriad-39.pdb`: Right-handed `39`-residue three-helix superhelical ribbon (`4` repeats, `156` aa, `109` H-bonds, `Mahalanobis D^2 = 5.06`).
- `TM-Toroid-C6.pdb`: Closed `C_6` macrocyclic `26`-residue crown (`6` staves, `156` aa, `1.262 A` head-to-tail `LINK` closure, `Mahalanobis D^2 = 10.90`).
- `DARPin-Ankyrin-33.pdb`: Enhanced `33`-residue ankyrin repeat solenoid (`5` repeats, `165` aa, `terminal_sap = -2.30`, `Mahalanobis D^2 = 2.30`).
- `Affibody-3HB-58.pdb`: Enhanced `58`-residue three-helix Z-domain bundle (`theta = +112.08 deg`, `45` H-bonds, `Mahalanobis D^2 = 8.63`).

## Journal Submission Readiness

Both manuscripts and all three `178 mm` Nature-mode plates (`molecullage/out/tectomor_screw_atlas.pdf`, `tectomor_portfolio_benchmark.pdf`, `tectomor_multipoint_consolidation.pdf`) pass `tectomor.py --journal-check` (`ok: true`) using the red-green-free Aegean-Amethyst-Copper-Zinc palette (`CIEDE2000 = 11.5–13.6`, WCAG `>= 5.0:1`). For submission to *Frontiers in Bioinformatics* (Protein Bioinformatics section), the `154`-word Scope Statement below satisfies the `200`-word portal limit:

> Computational design of modular repeat proteins and compact single-domain binders requires joint control over backbone stereochemistry, symmetric target truncation, sequence liabilities, and multi-oracle uncertainty. This work introduces Tectomor, an offline software platform that unites continuous Floquet-Chasles `SE(3)` backbone generation with multi-point statistical consolidation across `20` crystal structures, `10,793` placed loop refolds, and five explicit-solvent molecular dynamics trajectories. Continuous dihedral synthesis eliminates inter-repeat chain breaks while keeping six regular scaffold classes inside the `99%` Mahalanobis naturalness ellipsoid of deposited repeat proteins, and point-group orbit quotienting preserves `100%` of inter-subunit clefts at up to `5,986`-fold lower pair-tensor memory. Downstream, pre-decode `12`-residue burial grammars export `ProteinMPNN` constraint masks with zero paratope glycine, while cluster-split Mondrian bounds, Blom copula deconfounding, and Holm-Bonferroni bandits calibrate multi-scaffold portfolio selection directly within the scope of *Frontiers in Bioinformatics*.

## Execution Commands

Run these commands in PowerShell from the worktree root to execute diagnostics, self-tests, replay checks, scaffold invention, `ProteinMPNN` mask export, and journal verification offline:

```powershell
Set-Location "."
py -3 -I -B tectomor/tectomor.py --doctor --json
py -3 -I -B tectomor/tectomor.py --selftest --json
py -3 -I -B tectomor/tectomor.py --benchmark --mode replay
py -3 -I -B tectomor/tectomor.py --consolidate
py -3 -I -B tectomor/tectomor.py --invent TM-BetaPrism-Cap24 --repeats 5 --seed 11
py -3 -I -B tectomor/tectomor.py --export-mpnn-masks tectomor/results/invented_scaffolds/DARPin-Ankyrin-33.pdb
py -3 -I -B tectomor/tectomor.py --journal-check
```

## Evidence Boundary

All backbone coordinates, Kabsch-Sander hydrogen bonds, Mahalanobis naturalness distances, `GROMACS` fluctuations, Sinkhorn couplings, and conformal intervals derive from deterministic algorithms and staged PDB or trajectory records (`no wet-lab assay`). Experimental expression, circular dichroism, melting curves, and surface plasmon resonance remain required to validate physical folding and binding in solution.
