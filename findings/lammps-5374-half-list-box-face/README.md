# Found automatically by Symmetry Hunter (25 Dec 2026)

Two atoms, periodic box, lj/cut 2.5. The only difference between the two data files is that the whole
system (box and atoms) is moved by -16.352420867589821 along z. Physics: the energy must not change.
Atom 1 sits one rounding step below the top z face.

| build                                   | origin at z=0          | moved along z           |
|-----------------------------------------|------------------------|-------------------------|
| official LAMMPS develop 7a663ca33       | -0.025170982949467655  | -0.05034196589893529 (pair counted twice) |
| develop + PR #5397 fix (2cde7465)       | -0.025170982949467655  | -0.025170982949467614   |
| exact sum over periodic images (Python) | -0.02517098294946764   | -0.02517098294946762    |

Run: `lmp -in in.repro -var data data.origin0` and `lmp -in in.repro -var data data.shifted`
(serial, one process).
