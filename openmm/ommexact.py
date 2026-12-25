"""Brute-force exact energy for OpenMM CutoffPeriodic (reaction field + LJ, optional switch), no bonds, triclinic box.
Compares against OpenMM Reference and CPU on base / translated / renumbered geometry."""
import numpy as np, itertools, json, sys, random, ommhunt, openmm as mm
ONE_4PI_EPS0 = 138.935456
def exact(S, pos, box):
    rc = S['cutoff']; eps_s = 78.3; krf = (1 / rc**3) * (eps_s - 1) / (2 * eps_s + 1); crf = (1 / rc) * 3 * eps_s / (2 * eps_s + 1)
    B = np.array(box); N = len(pos); E = 0.0
    sh = [np.array(s) @ B for s in itertools.product(range(-3, 4), repeat=3)]
    for i in range(N):
        for j in range(i, N):
            for v in sh:
                if i == j: continue
                r = np.linalg.norm(pos[i] - pos[j] - v)
                if r >= rc: continue
                sig = 0.5 * (S['sig'][i] + S['sig'][j]); ep = np.sqrt(S['eps'][i] * S['eps'][j])
                lj = 4 * ep * ((sig / r)**12 - (sig / r)**6)
                if S['switch']:
                    rs = 0.8 * rc
                    if r > rs: x = (r - rs) / (rc - rs); lj *= 1 - 6 * x**5 + 15 * x**4 - 10 * x**3
                E += lj + ONE_4PI_EPS0 * S['q'][i] * S['q'][j] * (1 / r + krf * r * r - crf)
    return E
def omm(S, order, pos, box, plat, threads=None):
    S2 = dict(S); S2['dispcorr'] = False
    return ommhunt.evaluate(S2, order, pos, box, plat, threads)[0]
seeds = [int(x) for x in sys.argv[1:]]
for seed in seeds:
    S = ommhunt.make(seed)
    if S['method'] != 'CutoffPeriodic' or not S['tri'] or S['bonds']: continue
    L, t = S['L'], S['tilt']; box = [[L[0], 0, 0], [t[0], L[1], 0], [t[1], t[2], L[2]]]; N = len(S['x'])
    rng = random.Random(seed + 7); perm = np.array(rng.sample(range(N), N)); sh = ommhunt.npr_shift(rng)
    ex0 = exact(S, S['x'], box); ex1 = exact(S, S['x'] + sh, box)
    row = dict(seed=seed, N=N, exact_base=ex0, exact_moved=ex1,
               ref_base=omm(S, np.arange(N), S['x'], box, 'Reference'), ref_moved=omm(S, np.arange(N), S['x'] + sh, box, 'Reference'),
               ref_renum=omm(S, perm, S['x'], box, 'Reference'),
               cpu_base=omm(S, np.arange(N), S['x'], box, 'CPU', 2), cpu_moved=omm(S, np.arange(N), S['x'] + sh, box, 'CPU', 2))
    print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
