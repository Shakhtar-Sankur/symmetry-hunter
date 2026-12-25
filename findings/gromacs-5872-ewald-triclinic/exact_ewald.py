# Independent Ewald sum for the two-ion test, using the true reciprocal lattice of the box.
# beta is chosen like GROMACS calc_ewaldcoeff_q: erfc(beta * rcoulomb) = ewald-rtol.
# Real space: pairs with r < rcoulomb, no potential shift (coulomb-modifier = None). Units kJ/mol.
import numpy as np
from math import erfc, exp, pi, sqrt
ONE_4PI_EPS0 = 138.935458
rc, rtol = 1.0, 1e-7
lo, hi = 0.0, 10.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if erfc(mid * rc) > rtol else (lo, mid)
beta = 0.5 * (lo + hi)
q = [1.0, -1.0]
x = np.array([[0.4, 0.5, 0.6], [0.9, 0.8, 0.75]])

def ewald(box):
    V = abs(np.linalg.det(box)); rec = 2 * pi * np.linalg.inv(box).T       # rows = reciprocal vectors
    e_real = 0.0
    for i in range(2):
        for j in range(2):
            for n in np.ndindex(7, 7, 7):
                n = np.array(n) - 3
                if i == j and not n.any(): continue
                r = np.linalg.norm(x[j] - x[i] + n @ box)
                if r < rc: e_real += 0.5 * q[i] * q[j] * erfc(beta * r) / r
    e_rec = 0.0
    for m in np.ndindex(51, 51, 51):
        m = np.array(m) - 25
        if not m.any(): continue
        k = m @ rec; k2 = k @ k
        s = sum(q[i] * np.exp(1j * (k @ x[i])) for i in range(2))
        e_rec += 2 * pi / V * exp(-k2 / (4 * beta * beta)) / k2 * abs(s) ** 2
    return ONE_4PI_EPS0 * (e_real + e_rec - beta / sqrt(pi) * sum(v * v for v in q))

print('beta = %.6f nm^-1' % beta)
print('triclinic   exact: %.6f kJ/mol' % ewald(np.array([[3, 0, 0], [1.5, 3, 0], [1.5, 1.5, 3]], float)))
print('rectangular exact: %.6f kJ/mol' % ewald(np.diag([3.0, 3.0, 3.0])))
