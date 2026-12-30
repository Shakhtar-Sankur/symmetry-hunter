<img src="assets/banner.jpg" alt="Symmetry Hunter: six science codes tested against the laws of physics every night" width="100%">

# Symmetry Hunter

By **[Sankur Kundu](https://shakhtar-sankur.github.io)** · **[Live page](https://shakhtar-sankur.github.io/symmetry-hunter/)**

Automatic consistency testing for molecular simulation and quantum chemistry codes.

Physics gives every simulation rules that must hold exactly: moving the whole system, renumbering the atoms, running on more threads or more processors, or writing the same box in a different but equivalent form must not change the energy or the forces. Symmetry Hunter generates thousands of random systems, applies these transformations, and flags any result that changes by more than rounding. Where possible it also compares against an independent exact calculation (brute-force image sums, an independent Ewald sum).

It needs no reference data and no knowledge of the code's internals, so it finds bugs in corners that ordinary tests do not reach: atoms one rounding step from a box face, tilted (triclinic) boxes, rarely used method combinations.

**Technical report:** [PDF](docs/report/symmetry-hunter-report.pdf) · [web](https://shakhtar-sankur.github.io/symmetry-hunter/report/) (method, false-alarm controls, findings, how to rerun everything).

## Findings

New bugs, reported upstream:

| code | what | report |
|---|---|---|
| GROMACS 2026.4 (and 2023.3) | `coulombtype = Ewald` ignores the box tilt in the reciprocal sum, so energies and forces are wrong in triclinic boxes (up to 55 % in forces) and change when the system is translated. Tested fix included. | [gromacs#5872](https://gitlab.com/gromacs/gromacs/-/work_items/5872) |
| LAMMPS develop | An atom one rounding step below a non-periodic upper boundary is lost (`change_box all triclinic`) or rejected (zero-tilt triclinic data file) because `Domain::x2lamda()` rounds its reduced coordinate to exactly 1.0. | [lammps#5409](https://github.com/lammps/lammps/issues/5409) |
| PySCF 2.15.1 | Gamma-point FFTDF integrals crash with "buffer is too small for requested array" when the memory-based block size is smaller than the number of AOs; triggered by an equivalent, more skewed description of the same crystal. One-line fix included. | [pyscf#3756](https://github.com/pyscf/pyscf/issues/3756) |
| EPA SWMM 5.2.4 | Three findings from the [simulation certification](https://github.com/Shakhtar-Sankur/simulation-certification), now checked nightly: a buffer overflow on the input path (`realpath()` into the 260-byte `InpDir`); rounded unit constants (same network up to 3.3 % apart in US vs SI units); a loose kinematic-wave tolerance (input order changes flows by up to 0.67 %). Tested fixes included. | [#253](https://github.com/USEPA/Stormwater-Management-Model/issues/253), [#254](https://github.com/USEPA/Stormwater-Management-Model/issues/254), [#255](https://github.com/USEPA/Stormwater-Management-Model/issues/255) |

Known bugs it found again on its own (useful as a check that the method works):

| code | what | existing report |
|---|---|---|
| LAMMPS | half neighbor list counts a pair twice / misses it when an atom sits on a box face (2-atom reproducer in `findings/`) | [lammps#5374](https://github.com/lammps/lammps/issues/5374), fix proposed in [lammps#5397](https://github.com/lammps/lammps/pull/5397) |
| OpenMM 8.6.1 | Reference platform gives wrong, atom-order-dependent energies in triclinic boxes | [openmm#5612](https://github.com/openmm/openmm/issues/5612) |
| GROMACS 2026.4 | LJ-PME with free energy gives wrong energies and dV/dλ | [gromacs#5716](https://gitlab.com/gromacs/gromacs/-/issues/5716), fixed after 2026.4 |
| GROMACS 2023.3 | invalid memory read (crash) with an atom far outside a triclinic box | [gromacs#5002](https://gitlab.com/gromacs/gromacs/-/issues/5002), fixed in 2024 |

## Runs so far (December 2026)

| code | random systems | new bugs | known bugs found again |
|---|---|---|---|
| LAMMPS (develop) | 620 general + 300 edge-placement | 1 | 1 |
| GROMACS 2023.3 / 2026.4 | 200 general + 80 free-energy | 1 | 2 |
| OpenMM 8.6.1 | 300 | 0 | 1 |
| PySCF 2.15.1 | 300 crystals (3D and 2D, skewed cells) + SCF checks | 1 | 0 |

## Nightly watch

A GitHub Actions workflow (`.github/workflows/nightly.yml`) runs every night at 20:23 UTC. It installs the latest conda-forge releases of LAMMPS, GROMACS (double precision), OpenMM, PySCF and USGS MODFLOW 6, and EPA SWMM 5 from PyPI, tests a new batch of random systems in each (seeds come from the date, so any night can be re-run exactly), and publishes the results to the dashboard: **https://shakhtar-sankur.github.io/symmetry-hunter/**

Every result is sorted into *known* (matches a bug already reported upstream), *clean*, or *needs review*. A needs-review result opens an issue in this repository with the seed and the saved inputs; it is reduced and checked by hand against the latest release before anything is reported upstream. Run it locally with `python watch/nightly.py CODE --scale 0.1`.

## Physics certificates

Every night the workflow also writes a **certificate** for each code: the release tested, how many random models, each physics rule with the largest deviation seen and its tolerance, the known upstream issues seen (with links), and how many results matched no known report. Verdicts are *pass*, *pass with known issues* or *findings under review*.

Each certificate is signed with [Sigstore](https://www.sigstore.dev/) keyless signing inside GitHub Actions, so the signature proves it was produced by this repository's public `nightly.yml` workflow and has not been edited since. No private key exists that could be stolen or misused.

- Certificates: **https://shakhtar-sankur.github.io/symmetry-hunter/certificates/**
- Verify one:

```
cosign verify-blob swmm.json --bundle swmm.json.sigstore.json \
  --certificate-identity-regexp 'https://github.com/Shakhtar-Sankur/symmetry-hunter/.github/workflows/nightly.yml@.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

MODFLOW 6 and SWMM 5 rules come from the [simulation-certification](https://github.com/Shakhtar-Sankur/simulation-certification) project: mirror, transpose, scaling, superposition, well, river, drain and package order or splitting, solver choice and water budget for MODFLOW; renaming, input order, US vs SI units and continuity for SWMM.

## What is tested

**LAMMPS** (`lammps/`): 22 pair styles (LJ family, Coulomb cut/DSF/Wolf, Ewald, PPPM, Buckingham, Born, Morse, Yukawa, Mie, Gauss, Beck, soft, EAM, Stillinger-Weber, Tersoff), molecules with bonds, angles and dihedrals, orthogonal and triclinic boxes, short dynamics. Transformations: renumbering, translation with wrapping, moving the box origin, axis permutation, conversion to triclinic, 1-4 MPI ranks on different processor grids, OpenMP threads, newton on/off, neighbor-list settings. `edgehunt.py` places atoms exactly on, and one rounding step beside, every box face and processor split plane, and checks reading, restarts, `write_data`, `replicate`, `change_box` and zero-step runs.

**GROMACS** (`gromacs/`, double precision): Lennard-Jones (plain, shifted, force- and potential-switched), reaction-field, PME, Ewald, LJ-PME; rectangular and triclinic boxes. Checks: renumbering, translation, lattice-vector shifts of single atoms, OpenMP threads, domain decomposition, neighbor-list settings, and exact brute-force agreement for Lennard-Jones. `gmxfep.py` checks the free-energy code: swapping the A and B states with λ → 1-λ, λ endpoints against plain topologies, dV/dλ against finite differences, foreign-λ energies against direct runs, all with Beutler and Gapsys soft-core.

**OpenMM** (`openmm/`): cutoff (periodic and non-periodic), Ewald, PME, LJ-PME, no cutoff; Reference and CPU platforms; `ommexact.py` computes exact periodic image sums.

## Running

```
# LAMMPS (needs a LAMMPS binary with MANYBODY, MOLECULE, KSPACE, EXTRA-PAIR, OPENMP)
LMP=/path/to/lmp python3 lammps/hunt.py 0 100 out.jsonl          # seeds 0-99
LMP=/path/to/lmp python3 lammps/edgehunt.py edge.jsonl 0 100

# GROMACS (double-precision gmx_d)
GMX=/path/to/gmx_d python3 gromacs/gmxhunt.py g.jsonl 0 100
GMX=/path/to/gmx_d python3 gromacs/gmxfep.py f.jsonl 0 50

# OpenMM
python3 openmm/ommhunt.py 0 100 omm.jsonl
python3 openmm/ommexact.py 12 57                              # exact image sums for given seeds
```

Each line of the output file is one random system with its violations. Systems without violations are deleted from the work directory; failing ones are kept with their inputs so they can be rerun by hand. Every reported bug was reduced to a minimal input, checked against the latest release, and searched for in the project's issue tracker before it was reported.

## License

MIT. Copyright (c) 2026 Sankur Kundu.
