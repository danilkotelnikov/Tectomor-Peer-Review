# Tectomor

Author: Danil Kotelnikov  
Date: 02.XII.2026  
Licence: Arc Science Proprietary (`LICENSE-PROPRIETARY.md`), with royalty-free academic research and peer-review access (`--academic-capsule`, `--peer-review-archive`).

## Overview

Tectomor is a proprietary Python software engine for regular mini-protein binder design, joint structure-sequence representation, orbit-quotiented symmetry cropping, cloud multi-oracle execution, and multi-point statistical consolidation. It extracts superhelical invariants from experimental structures and stores proper `SE(3)` local coordinate frames (`det(R) >= 0.9999`) inside `JointScaffold` containers. Pre-decode masks eliminate paratope glycine (`48/48` `0.00%`) and chemical liabilities prior to `ProteinMPNN`/`SolubleMPNN` sampling. Downstream modules rank multi-scaffold candidates using calibrated Platt-Mondrian intervals, Holm-Bonferroni selection (`BaSE-HB`), Blom copula deconfounding, and `3D` Pareto consolidation.

- **Unified Computational IMRaD Manuscript (*BMC Bioinformatics*):** `manuscript/tectomor_imrad_manuscript.md` (sole author: `Danil Kotelnikov`) unifies `SE(3)` Floquet-Chasles backbone geometry with `BIOMT` quotient stars (`100.0%` cleft recall, up to `5,986.0x` pair-memory reduction). It consolidates `10,793` staged refolds (`3.56x` `NanoBodyBuilder2` rescue, separated from Korbeld et al. 2026 monomer realignment) with live cloud GPU runs. Those cloud runs cover `72` `ProteinMPNN`/`SolubleMPNN` sequences, `72` `ESMFold`/`NanoBodyBuilder2` monomers, `18` `Chai-1`/`Boltz-2` co-folds, `17/18` negative-energy `OpenMM` minimizations (`1` `TM-VHH-IgV` steric outlier flagged), and `4` x `0.1 ns` triclinic `PBC`-unwrapped `GROMACS` trajectories. Multi-point consolidation reports `norm01 HV = 0.68816`, unrescaled `HV = 0.48984`, and `VIF = 1.5446`, separating the companion `300`-campaign synthetic ablation (`is_synthetic_simulation = true`).

## Engine Modules

Ten modular components implement the corpus extraction, structural representation, sequence-grammar, cloud execution, and statistical workflows inside `tectomor/engine/`:

| Module | File | Function |
|---|---|---|
| Provenance ledger | `engine/ledger.py` | Chains code, fixture, parameter, and output `SHA-256` digests with portable POSIX paths. |
| Corpus extractor | `engine/corpus_extractor.py` | Parses `PDB`, `mmCIF`, and `ANDD` (`real`) structures to extract Chasles invariants, dihedrals, caps, and role priors. |
| Joint scaffold container | `engine/joint_scaffold.py` | Synchronizes `[L, 5, 3]` coordinates, proper `SE(3)` frames, sequence, logits, disulfides, and oracle metrics. |
| Floquet screw inventor | `engine/screw_manifold.py` | Builds continuous covalent `NeRF` repeat chains, extracts Chasles invariants, and steers turns via `SMC`. |
| Symmetry quotient | `engine/symmetry_quotient.py` | Expands proper `BIOMT` point groups, fits Monge curvature patches, and converges `49` Sinkhorn `OT` pairs (`L1_err < 1e-6`). |
| Scaffold role grammar | `engine/scaffold_grammar.py` | Assigns `3D` burial, `SAP`, and `12`-residue paratope roles while exporting `ProteinMPNN` JSONL masks. |
| Cloud GPU runner | `engine/ibm_compute.py` | Manages remote GPU provisioning, `ProteinMPNN`/`ESMFold`/`NB2`/`Chai-1`/`Boltz-2`/`OpenMM`/`GROMACS` runs, and teardown. |
| Conformal portfolio | `engine/conformal_portfolio.py` | De-buffers loop residuals, fits staged and live Platt-Mondrian bounds, unwraps `PBC` `MD`, and runs `BaSE-HB` + `DPP`. |
| Multi-point consolidation | `engine/multipoint_consolidation.py` | Integrates cloud runs, `19` crystal PDBs plus `AFDB F1MUI7` (`NCAPG`), `10,793` refolds, Mahalanobis `D^2`, Blom copula, `3D` Pareto `HV`, and `SOTA` tables. |
| Benchmark runner | `engine/benchmark_suite.py` | Stages clean-room fixtures and executes reproducible benchmarks across fixed seeds. |

## Continuous Scaffold Repertoire

Every scaffold in `results/invented_scaffolds/` carries continuous main-chain peptide geometry (`0` chain breaks `> 1.65 A`, `0` non-bonded `N, CA, C, O, CB` clashes below `2.35 A`) inside the `99%` crystal Mahalanobis naturalness ellipsoid:

- `TM-AlphaSol-L28.pdb`: Left-handed `28`-residue alpha-hairpin solenoid (`5` repeats, `140` aa, `theta = -28.02 deg`, `terminal_sap = -1.78`, `Mahalanobis D^2 = 11.20`).
- `TM-BetaPrism-Cap24.pdb`: Left-handed `24`-residue triangular beta-prism solenoid (`5` repeats, `120` aa, `43` inter-rung beta-ladder H-bonds, `Mahalanobis D^2 = 4.72`).
- `TM-HeliTriad-39.pdb`: Right-handed `39`-residue three-helix superhelical ribbon (`4` repeats, `156` aa, `109` H-bonds, `Mahalanobis D^2 = 5.06`).
- `TM-Toroid-C6.pdb`: Closed `C_6` macrocyclic `26`-residue crown (`6` staves, `156` aa, `1.262 A` head-to-tail `LINK` closure, `Mahalanobis D^2 = 10.90`).
- `DARPin-Ankyrin-33.pdb`: Enhanced `33`-residue ankyrin repeat solenoid (`5` repeats, `165` aa, `terminal_sap = -2.30`, `Mahalanobis D^2 = 2.30`).
- `Affibody-3HB-58.pdb`: Enhanced `58`-residue three-helix Z-domain bundle (`theta = +112.08 deg`, `45` H-bonds, `Mahalanobis D^2 = 8.63`).

## Journal Submission Readiness

The unified IMRaD manuscript (`manuscript/tectomor_imrad_manuscript.md`) and all three `178 mm` Nature-mode plates (`molecullage/out/tectomor_screw_atlas.png`, `tectomor_portfolio_benchmark.png`, `tectomor_multipoint_consolidation.png`) pass `tectomor.py --journal-check` (`ok: true`, target journal *BMC Bioinformatics*) using the red-green-free Aegean-Amethyst-Copper-Zinc palette (`CIEDE2000 = 11.5–13.6`, WCAG `>= 5.0:1`).

## Data Availability

All preprocessed, zero-leftover compute data, `JointScaffold` packages, `ProteinMPNN` JSONL masks, co-folded complexes, `OpenMM` relaxed models, triclinic `PBC`-unwrapped `GROMACS` coordinates, consolidated statistical tables, and portable source code are publicly archived for peer review:

- **GitHub Repository:** https://github.com/danilkotelnikov/Tectomor-Peer-Review
- **GitHub Release (`v1.0.0`):** https://github.com/danilkotelnikov/Tectomor-Peer-Review/releases/tag/v1.0.0
- **Compute Archive (`6,483,427` bytes; SHA-256 `ec8d23e9ad8b3f9caf58f6ee8ecdc875910806a298c8f14e87f5afb1df038d6e`):** https://github.com/danilkotelnikov/Tectomor-Peer-Review/releases/download/v1.0.0/Tectomor_Peer_Review_Compute_Archive.zip
- **Checksums (`SHA256SUMS.txt`; SHA-256 `9df22db79d6aaec6b24c9d216803602fc3f9327cac3fb83be09b156384b2702e`):** https://github.com/danilkotelnikov/Tectomor-Peer-Review/releases/download/v1.0.0/SHA256SUMS.txt

## Execution Commands

Run these commands in PowerShell from the repository root to execute diagnostics, self-tests, ledger checks, replay checks, scaffold invention, `ProteinMPNN` mask export, and journal verification:

```powershell
py -3 -I -B tectomor/tectomor.py --doctor --json
py -3 -I -B tectomor/tectomor.py --selftest --json
py -3 -I -B tectomor/tectomor.py --verify-ledger --json
py -3 -I -B tectomor/tectomor.py --benchmark --mode replay
py -3 -I -B tectomor/tectomor.py --consolidate
py -3 -I -B tectomor/tectomor.py --invent TM-BetaPrism-Cap24 --repeats 5 --seed 11
py -3 -I -B tectomor/tectomor.py --export-mpnn-masks tectomor/results/invented_scaffolds/DARPin-Ankyrin-33.pdb
py -3 -I -B tectomor/tectomor.py --journal-check
```

## Evidence Boundary

All backbone coordinates, Kabsch-Sander hydrogen bonds, Mahalanobis naturalness distances, `ProteinMPNN`/`SolubleMPNN` scores, `ESMFold`/`NanoBodyBuilder2` refolds, `Chai-1`/`Boltz-2` co-folds, `OpenMM` energies, `0.1 ns` exploratory `GROMACS` fluctuations, Sinkhorn couplings, and conformal intervals derive strictly from computational algorithms and structural/trajectory records (`no wet-lab assay`). Experimental expression, circular dichroism, melting curves, and surface plasmon resonance remain required to validate physical folding and binding in solution.
