# Tectomor Peer-Review Compute Data, Manuscript, and Code Archive

Author: Danil Kotelnikov  
Licence: Arc Science Proprietary (`code/LICENSE-PROPRIETARY.md`), peer-review inspection enabled.

## Repository and Archive Contents

- `manuscript/tectomor_imrad_manuscript.md`: Unified computational-only *BMC Bioinformatics* IMRaD manuscript (`5,888` body words, `34` verified references).
- `figures/`: Finalized Nature-mode `178 mm` vector PDFs and `3000 px` PNG plates (`tectomor_screw_atlas`, `tectomor_portfolio_benchmark`, `tectomor_multipoint_consolidation`).
- `code/`: Portable Tectomor Python source engine (`tectomor.py`, `engine/`, `config/`, `fixtures/`, `remote/`).
- `data/scaffolds/` (in `v1.0.0` release archive): Six continuous covalent regular mini-protein scaffolds (`TM-AlphaSol-L28`, `TM-BetaPrism-Cap24`, `TM-HeliTriad-39`, `TM-Toroid-C6`, `DARPin-Ankyrin-33`, `Affibody-3HB-58`) in `.pdb`, `.json`, `.npz`, and `scaffolds_summary.csv`.
- `data/mpnn/` (in `v1.0.0` release archive): `ProteinMPNN` and `SolubleMPNN` sequence design outputs (`72` selected sequences across `8` scaffolds x `3` modes, `96` FASTA files, `24` role/omit masks, `mpnn_summary.csv`, `mpnn_results.json`).
- `data/monomers/` (in `v1.0.0` release archive): `72` refolded monomer PDBs (`54` `ESMFold`, `18` `NanoBodyBuilder2`) and `monomers_summary.csv`.
- `data/complexes/` (in `v1.0.0` release archive): `18` MSA-free complex co-folds (`9` `Chai-1`, `9` `Boltz-2`) on orbit-quotiented targets, `complexes_summary.csv`, and `quotient_stars.json`.
- `data/openmm/` (in `v1.0.0` release archive): `18` `Amber14` restrained-minimized PDBs and `openmm_summary.csv` (`TM-VHH-IgV__tectomor_soluble__top1__vs__8E8Z_VP1__boltz2` flagged at `+4,689,009.14 kJ/mol` and excluded from MD promotion).
- `data/gromacs_md/` (in `v1.0.0` release archive): `0.1 ns` (`100 ps`) explicit-solvent `300 K` / `310 K` GROMACS stability checks (`2` complexes x `2` temperatures x `1` replicate, `mmpbsa_ranking=false`), `.mdp` parameters, `16` cleaned `.xvg` profiles, tidy timeseries CSVs, `4` initial `proc.pdb`, `4` triclinic PBC-unwrapped `*_md_unwrapped.pdb` structures, and `md_pbc_corrected_summary.csv` (`9.6583 A` raw PBC jump vs `0.8556 A` unwrapped).
- `data/consolidation/` (in `v1.0.0` release archive): Multi-point consolidation outputs (`multipoint_consolidation.json`, `study1_screw_and_symmetry.json`, `study2_portfolio_and_grammar.json`, `portfolio_panel.csv`).
- `SHA256SUMS.txt`: Lexicographically sorted SHA-256 checksums for the `v1.0.0` compute archive (`9df22db79d6aaec6b24c9d216803602fc3f9327cac3fb83be09b156384b2702e`).

## Offline Verification Commands

```bash
sha256sum -c SHA256SUMS.txt
python3 code/tectomor.py --doctor --json
python3 code/tectomor.py --selftest --json
python3 code/tectomor.py --consolidate
```

## Full Compute Archive Download

Download `Tectomor_Peer_Review_Compute_Archive.zip` (SHA-256: `ec8d23e9ad8b3f9caf58f6ee8ecdc875910806a298c8f14e87f5afb1df038d6e`) and `SHA256SUMS.txt` (SHA-256: `9df22db79d6aaec6b24c9d216803602fc3f9327cac3fb83be09b156384b2702e`) from GitHub Releases (`v1.0.0`).
