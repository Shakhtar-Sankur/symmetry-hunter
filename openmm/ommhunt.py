"""Symmetry Hunter for OpenMM: same idea as for LAMMPS. A random periodic system with nonbonded (cutoff, Ewald, PME,
LJ-PME), bonds, angles, torsions and exclusions is evaluated as a base and as transformed variants; energy and forces
must agree to the precision of the engine."""
import numpy as np, random, json, sys, time, traceback
import openmm as mm, openmm.unit as u
NM, KJ = u.nanometer, u.kilojoule_per_mole
def make(seed):
    rng = random.Random(seed); npr = np.random.default_rng(seed)
    method = rng.choice(['CutoffPeriodic', 'Ewald', 'PME', 'LJPME', 'CutoffNonPeriodic', 'NoCutoff'])
    periodic = method not in ('CutoffNonPeriodic', 'NoCutoff')
    n = [rng.randint(3, 6) for _ in range(3)]; a = rng.uniform(0.3, 0.4)
    L = np.array(n) * a
    cutoff = round(rng.uniform(0.7, 0.95), 3) if periodic else 1.0
    L = np.maximum(L, 2.05 * cutoff) if periodic else L       # OpenMM requires cutoff < half box
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3) * (L / np.array(n))
    g = g + npr.uniform(-0.1, 0.1, g.shape) * a
    face = npr.random(len(g)) < 0.15
    for i in np.flatnonzero(face):
        ax = rng.randrange(3)
        if g[i, ax] < 0.5 * a: g[i, ax] = 0.0
    tri = periodic and method != 'Ewald' and rng.random() < 0.35      # Ewald does not support non-rectangular boxes (documented)
    tilt = [0, 0, 0]
    if tri:   # OpenMM reduced form: a=(ax,0,0) b=(bx,by,0) c=(cx,cy,cz) with |bx|<=ax/2 etc.
        tilt = [rng.uniform(-0.45, 0.45) * L[0], rng.uniform(-0.45, 0.45) * L[0], rng.uniform(-0.45, 0.45) * L[1]]
        H = np.array([[L[0], 0, 0], [tilt[0], L[1], 0], [tilt[1], tilt[2], L[2]]]); g = (g / L) @ H
        V = abs(np.linalg.det(H)); w = min(V / np.linalg.norm(np.cross(H[(k + 1) % 3], H[(k + 2) % 3])) for k in range(3))
        cutoff = round(min(cutoff, 0.95 * w / 2), 4)             # keep cutoff below half the true (perpendicular) box width
    N = len(g); q = npr.uniform(-0.6, 0.6, N); q -= q.mean()
    sig = npr.uniform(0.25, 0.32, N); eps = npr.uniform(0.2, 1.0, N)
    # molecules: bonds between near neighbours (minimum image), angles, torsions; exclusions/exceptions from bonds
    d = g[:, None] - g[None]
    if periodic:
        for k in range(3): d[..., k] -= L[k] * np.rint(d[..., k] / L[k]) if not tri else 0
    r = np.linalg.norm(d, axis=-1); np.fill_diagonal(r, 9)
    bonds = []; deg = np.zeros(N, int)
    if not tri:
        prs = [(i, j) for i in range(N) for j in range(i + 1, N) if r[i, j] < 1.2 * a]; rng.shuffle(prs)
        for i, j in prs:
            if deg[i] < 2 and deg[j] < 2 and rng.random() < 0.5: bonds.append((i, j)); deg[i] += 1; deg[j] += 1
    return dict(seed=seed, method=method, periodic=periodic, L=L, tri=tri, tilt=tilt, x=g, q=q, sig=sig, eps=eps, cutoff=cutoff,
                bonds=bonds, switch=rng.random() < 0.4, dispcorr=rng.random() < 0.5, a=a)
def build(S, order, pos, box):
    N = len(S['x']); inv = np.argsort(order); s = mm.System()
    for _ in range(N): s.addParticle(12.0)
    if box is not None: s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*v) * NM for v in box])
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(getattr(mm.NonbondedForce, S['method'])); nb.setCutoffDistance(S['cutoff'] * NM)
    if S['switch']: nb.setUseSwitchingFunction(True); nb.setSwitchingDistance(0.8 * S['cutoff'] * NM)
    nb.setUseDispersionCorrection(S['dispcorr']); nb.setEwaldErrorTolerance(1e-6)
    for k in range(N): o = order[k]; nb.addParticle(S['q'][o], S['sig'][o], S['eps'][o])
    hb = mm.HarmonicBondForce(); ha = mm.HarmonicAngleForce(); pt = mm.PeriodicTorsionForce()
    nbr = {i: [] for i in range(N)}
    for i, j in S['bonds']: hb.addBond(int(inv[i]), int(inv[j]), S['a'], 5000.0); nbr[i].append(j); nbr[j].append(i)
    for j in range(N):
        if len(nbr[j]) == 2: ha.addAngle(int(inv[nbr[j][0]]), int(inv[j]), int(inv[nbr[j][1]]), 1.9, 200.0)
    for i, j in S['bonds']:
        for a_ in nbr[i]:
            for d_ in nbr[j]:
                if a_ != j and d_ != i and a_ != d_: pt.addTorsion(int(inv[a_]), int(inv[i]), int(inv[j]), int(inv[d_]), 3, 0.3, 2.0)
    if S['bonds']: nb.createExceptionsFromBonds([(int(inv[i]), int(inv[j])) for i, j in S['bonds']], 0.8333, 0.5)
    for f in (nb, hb, ha, pt): s.addForce(f)
    if S['bonds'] and S['periodic']:
        for f in (hb, ha, pt): f.setUsesPeriodicBoundaryConditions(True)
    return s
def evaluate(S, order, pos, box, platform='Reference', threads=None):
    s = build(S, order, pos, box)
    plat = mm.Platform.getPlatformByName(platform); props = {}
    if platform == 'CPU' and threads: props['Threads'] = str(threads)
    c = mm.Context(s, mm.VerletIntegrator(0.001), plat, props)
    if box is not None: c.setPeriodicBoxVectors(*[mm.Vec3(*v) * NM for v in box])
    c.setPositions(pos[order] * NM)
    st = c.getState(getEnergy=True, getForces=True)
    E = st.getPotentialEnergy().value_in_unit(KJ); F = np.array(st.getForces(asNumpy=True).value_in_unit(KJ / NM))
    Fo = np.empty_like(F); Fo[order] = F
    return E, Fo
def one(seed):
    S = make(seed); rng = random.Random(seed + 7); N = len(S['x']); L = S['L']
    box = None
    if S['periodic']: box = [[L[0], 0, 0], [S['tilt'][0], L[1], 0], [S['tilt'][1], S['tilt'][2], L[2]]]
    base = evaluate(S, np.arange(N), S['x'], box)
    V = [('renumber', dict(order=np.array(rng.sample(range(N), N)))),
         ('cpu-1thread', dict(platform='CPU', threads=1)), ('cpu-4threads', dict(platform='CPU', threads=4))]
    if S['method'] not in ('PME', 'LJPME'):                    # PME grids are not exactly translation invariant
        sh = npr_shift(rng)
        V.append(('translate', dict(shift=sh))); V.append(('translate-cpu', dict(shift=sh, platform='CPU', threads=2)))
        if S['periodic']:
            im = [rng.randint(-3, 3) for _ in range(3)]
            V.append(('image-shift', dict(image=im))); V.append(('image-shift-cpu', dict(image=im, platform='CPU', threads=2)))
    else:
        V.append(('translate-pme', dict(shift=npr_shift(rng), tol=1e-3)))
    out = []
    for name, o in V:
        order = o.get('order', np.arange(N)); pos = S['x'].copy()
        if 'shift' in o: pos = pos + o['shift']
        if 'image' in o: pos = pos + np.array(o['image']) @ np.array(box)    # move every atom by a whole box vector
        try: E, F = evaluate(S, order, pos, box, o.get('platform', 'Reference'), o.get('threads'))
        except Exception as e: out.append(dict(variant=name, kind='error-only-in-variant', msg=str(e)[:200])); continue
        prec = 1e-4 if o.get('platform') == 'CPU' else o.get('tol', 1e-9)
        dE = abs(E - base[0]) / (abs(base[0]) + N * 1e-3); dF = np.abs(F - base[1]).max() / (np.abs(base[1]).max() + 1e-9)
        if dE > prec or dF > max(prec * 10, 1e-8):
            out.append(dict(variant=name, kind='physics-violation', rel_dE=dE, rel_dF=dF, E_base=base[0], E_var=E))
    return dict(seed=seed, method=S['method'], N=N, tri=S['tri'], bonds=len(S['bonds']), switch=S['switch'], dispcorr=S['dispcorr'], findings=out)
def npr_shift(rng): return np.array([rng.uniform(-3, 3) for _ in range(3)])
if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2]); outf = sys.argv[3]
    for seed in range(a, b):
        t = time.time()
        try: r = one(seed)
        except Exception as e: r = dict(seed=seed, status='base-failed', err=traceback.format_exc()[-300:])
        r['sec'] = round(time.time() - t, 1); open(outf, 'a').write(json.dumps(r, default=float) + '\n')
        if r.get('findings') or r.get('status'): print(json.dumps(r, default=float)[:500], flush=True)
