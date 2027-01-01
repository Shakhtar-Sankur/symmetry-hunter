# Edge sweep: atoms placed exactly on / one ulp beside box faces and processor split planes,
# then the same system is pushed through operations that must not change it.
# Checks: atom count kept, potential energy unchanged (replicate: count and energy doubled).
import itertools, json, os, shutil, subprocess, sys
from fractions import Fraction as Fr
import numpy as np

LMP = os.environ.get('LMP', 'lmp')
RC = 2.5
OUT = sys.argv[1] if len(sys.argv) > 1 else 'edge.jsonl'
SEED0, NSYS = int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 50
WORK = 'edgework'

def make(seed):
    rng = np.random.default_rng(seed)
    bnd = [rng.choice(['p', 'f', 's', 'm'], p=[.35, .35, .15, .15]) for _ in range(3)]
    L = rng.uniform(5.2, 11.0, 3)
    lo = np.array([rng.choice([0.0, -L[k] / 2, -1000.0, 1000.0, -7.3e4, rng.uniform(-50, 50)]) for k in range(3)])
    L = np.where(rng.random(3) < .3, np.round(L, 0), L)
    hi = lo + L
    hi = np.array([float(np.float64(lo[k]) + np.float64(L[k])) for k in range(3)])
    nsplit = int(rng.choice([2, 3, 4]))
    edge = []
    for k in range(3):
        cand = [lo[k], np.nextafter(lo[k], np.inf), np.nextafter(hi[k], -np.inf)]
        for i in range(1, nsplit):
            s = lo[k] + (hi[k] - lo[k]) * (i / nsplit)
            cand += [np.nextafter(s, -np.inf), s, np.nextafter(s, np.inf)]
        edge += [(k, c) for c in cand]
    pts = []
    def ok(p, dmin=0.95):
        for q in pts:
            d = np.array(p) - np.array(q)
            for k in range(3):
                if bnd[k] == 'p': d[k] -= (hi[k] - lo[k]) * np.round(d[k] / (hi[k] - lo[k]))
            if np.sqrt((d * d).sum()) < dmin: return False
        return True
    for k, c in edge:
        for _ in range(200):
            p = [rng.uniform(lo[j] + 0.3, hi[j] - 0.3) if j != k else c for j in range(3)]
            if ok(p): pts.append(p); break
    for _ in range(int(rng.integers(5, 30))):
        for _ in range(200):
            p = [rng.uniform(lo[j], hi[j]) for j in range(3)]
            if all(lo[j] <= p[j] < hi[j] for j in range(3)) and ok(p): pts.append(p); break
    pts = [p for p in pts if all(lo[j] <= p[j] < hi[j] for j in range(3))]
    # atoms that trigger the already-reported bug (1 ulp below hi of a non-periodic dim, triclinic only)
    known = [i for i, p in enumerate(pts) if any(bnd[k] != 'p' and p[k] == np.nextafter(hi[k], -np.inf) for k in range(3))]
    return dict(seed=seed, bnd=''.join(bnd), lo=lo.tolist(), hi=hi.tolist(), x=pts, nsplit=nsplit, known=known)

def data(path, s, tri=False, drop=()):
    s = dict(s, x=[p for i, p in enumerate(s['x']) if i not in set(drop)])
    with open(path, 'w') as f:
        f.write('edge\n\n%d atoms\n1 atom types\n\n' % len(s['x']))
        for k, a in enumerate('xyz'): f.write('%.17g %.17g %slo %shi\n' % (s['lo'][k], s['hi'][k], a, a))
        if tri: f.write('0 0 0 xy xz yz\n')
        f.write('\nMasses\n\n1 1.0\n\nAtoms # atomic\n\n')
        for i, p in enumerate(s['x']): f.write('%d 1 %.17g %.17g %.17g\n' % (i + 1, *p))

HEAD = 'units lj\natom_style atomic\nboundary {b}\n{proc}\n'
POT = 'pair_style lj/cut 2.5\npair_coeff 1 1 1.0 1.0\nneighbor 0.3 bin\nthermo_style custom step atoms pe\nthermo_modify format float %.17g\n'

def variants(s):
    b = ' '.join(s['bnd']); n = s['nsplit']
    V = {'base': (1, HEAD.format(b=b, proc='') + 'read_data d.ortho\n' + POT + 'run 0 post no\n')}
    for np_, grid in ((n, f'{n} 1 1'), (n, f'1 {n} 1'), (n, f'1 1 {n}'), (4, '2 2 1'), (4, '1 2 2')):
        V[f'np{np_}-{grid.replace(" ", "")}'] = (np_, HEAD.format(b=b, proc=f'processors {grid}') + 'read_data d.ortho\n' + POT + 'run 0 post no\n')
    V['clean-base'] = (1, HEAD.format(b=b, proc='') + 'read_data d.ortho_c\n' + POT + 'run 0 post no\n')
    V['clean-tri-change'] = (1, HEAD.format(b=b, proc='') + 'read_data d.ortho_c\nchange_box all triclinic\n' + POT + 'run 0 post no\n')
    V['clean-tri-read'] = (1, HEAD.format(b=b, proc='') + 'read_data d.tri_c\n' + POT + 'run 0 post no\n')
    V[f'clean-tri-read-np{n}'] = (n, HEAD.format(b=b, proc=f'processors {n} 1 1') + 'read_data d.tri_c\n' + POT + 'run 0 post no\n')
    V[f'clean-tri-read-np{n}z'] = (n, HEAD.format(b=b, proc=f'processors 1 1 {n}') + 'read_data d.tri_c\n' + POT + 'run 0 post no\n')
    V['clean-tri-restart'] = (1, HEAD.format(b=b, proc='') + 'read_data d.tri_c\n' + POT + 'write_restart r.bin\nclear\nread_restart r.bin\n' + POT + 'run 0 post no\n')
    V['clean-tri-writedata'] = (1, HEAD.format(b=b, proc='') + 'read_data d.tri_c\nwrite_data d.rt\nclear\n' + HEAD.format(b=b, proc='') + 'read_data d.rt\n' + POT + 'run 0 post no\n')
    V['tri-change'] = (1, HEAD.format(b=b, proc='') + 'read_data d.ortho\nchange_box all triclinic\n' + POT + 'run 0 post no\n')
    V['tri-read'] = (1, HEAD.format(b=b, proc='') + 'read_data d.tri\n' + POT + 'run 0 post no\n')
    V[f'tri-read-np{n}'] = (n, HEAD.format(b=b, proc=f'processors {n} 1 1') + 'read_data d.tri\n' + POT + 'run 0 post no\n')
    V[f'tri-read-np{n}z'] = (n, HEAD.format(b=b, proc=f'processors 1 1 {n}') + 'read_data d.tri\n' + POT + 'run 0 post no\n')
    V['writedata'] = (1, HEAD.format(b=b, proc='') + 'read_data d.ortho\nwrite_data d.rt\nclear\n' + HEAD.format(b=b, proc='') + 'read_data d.rt\n' + POT + 'run 0 post no\n')
    V['restart'] = (1, HEAD.format(b=b, proc='') + 'read_data d.ortho\n' + POT + 'write_restart r.bin\nclear\nread_restart r.bin\n' + POT + 'run 0 post no\n')
    V[f'restart-np{n}'] = (n, HEAD.format(b=b, proc='') + 'read_data d.ortho\n' + POT + 'write_restart r.bin\nclear\nread_restart r.bin\n' + POT + 'run 0 post no\n')
    V['displace0'] = (1, HEAD.format(b=b, proc='') + 'read_data d.ortho\ndisplace_atoms all move 0 0 0\n' + POT + 'run 0 post no\n')
    fin = ' '.join('%s final %.17g %.17g' % (a, s['lo'][k], s['hi'][k]) for k, a in enumerate('xyz'))
    V['changebox-same'] = (1, HEAD.format(b=b, proc='') + f'read_data d.ortho\nchange_box all {fin}\n' + POT + 'run 0 post no\n')
    V[f'run-dt0-np{n}'] = (n, HEAD.format(b=b, proc='') + 'read_data d.ortho\n' + POT + 'timestep 0.0\nfix 1 all nve\nneigh_modify every 1 delay 0 check no\nrun 3 post no\n')
    per = [k for k in range(3) if s['bnd'][k] == 'p']
    if per:
        r = ['1', '1', '1']; r[per[0]] = '2'
        V['replicate'] = (1, HEAD.format(b=b, proc='') + f'read_data d.ortho\nreplicate {" ".join(r)}\n' + POT + 'run 0 post no\n')
    return V

def run(d, inp, np_):
    os.makedirs(d, exist_ok=True); open(f'{d}/in.lmp', 'w').write(inp)
    cmd = ([LMP] if np_ == 1 else ['mpirun', '--allow-run-as-root', '--oversubscribe', '-np', str(np_), LMP]) + ['-in', 'in.lmp', '-log', 'log.lammps', '-screen', 'none', '-nocite']
    if np_ > 1 and not shutil.which('mpirun'): return dict(err='mpirun not available')
    try: p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired: return dict(err='timeout')
    log = open(f'{d}/log.lammps').read() if os.path.exists(f'{d}/log.lammps') else ''
    e = next((l.strip() for l in log.splitlines() if 'ERROR' in l), None)
    if e: return dict(err=e[:200])
    if np_ > 1 and p.returncode != 0:            # mpirun itself failed: the case did not run
        return dict(err='MPI-LAUNCH: ' + ' '.join((p.stderr or '').split())[:400])
    th = [l.split() for l in log.splitlines() if len(l.split()) == 3 and l.split()[0].isdigit()]
    if not th: return dict(err='no thermo')
    return dict(n=int(th[-1][1]), pe=float(th[-1][2]))

def exact_pairs(s, X):
    """Every pair inside the cutoff, periodic images included, from exact rational coordinates.
    Returns [(energy per atom, on_face)]; on_face = the pair crosses a periodic face that one of its atoms sits on
    (within two rounding steps), the only pairs that lammps#5374 can miss or count twice."""
    n = len(X); L = [Fr(s['hi'][k]) - Fr(s['lo'][k]) for k in range(3)]; Q = [[Fr(float(c)) for c in p] for p in X]
    face = [[any(abs(float(p[k]) - f) <= 2 * np.spacing(max(abs(f), abs(float(p[k])))) for f in (s['lo'][k], s['hi'][k])) for k in range(3)] for p in X]
    shifts = list(itertools.product(*[(-1, 0, 1) if b == 'p' else (0,) for b in s['bnd']])); out = []
    for i in range(n):
        for j in range(i, n):
            for sh in shifts:
                if i == j and sh <= (0, 0, 0): continue
                r2 = sum((Q[i][k] - Q[j][k] - sh[k] * L[k]) ** 2 for k in range(3))
                if r2 < Fr(RC) ** 2:
                    r = float(r2); out.append((4 * (r ** -6 - r ** -3) / n, any(sh[k] and (face[i][k] or face[j][k]) for k in range(3))))
    return out

def explained(delta, pairs, tol=1e-9, most=3, copies=1):
    """True if an energy error is exactly the sum of at most `most` missed (-) or doubled (+) pairs at a periodic face.
    A replicated box holds `copies` images of every pair, each of which can be wrong; energies are per atom, so the
    error is scaled back to the original box."""
    delta *= copies
    if abs(delta) <= tol: return True
    e = [p[0] for p in pairs if p[1] and abs(p[0]) > tol] * copies
    return any(abs(sum(c) - d) <= tol for d in (delta, -delta) for m in range(1, most + 1) for c in itertools.combinations(e, m))

with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        s = make(seed); d = f'{WORK}/{seed}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        data(f'{d}/d.ortho', s); data(f'{d}/d.tri', s, tri=True)
        data(f'{d}/d.ortho_c', s, drop=s['known']); data(f'{d}/d.tri_c', s, tri=True, drop=s['known'])
        res = {}
        for name, (np_, inp) in variants(s).items():
            vd = f'{d}/{name}'; os.makedirs(vd, exist_ok=True)
            for f in ('d.ortho', 'd.tri', 'd.ortho_c', 'd.tri_c'): shutil.copy(f'{d}/{f}', vd)
            res[name] = run(vd, inp, np_)
        b = res['base']; viol = []; known = []; k5374 = []; pairs = {}
        mpi_not_run = sorted(k for k, r in res.items() if str(r.get('err', '')).startswith('MPI-LAUNCH'))
        if 'err' not in b:
            N = len(s['x'])
            if b['n'] != N: viol.append(('base', f'n {b["n"]} != {N}'))
            for k, r in res.items():
                if k in ('base', 'clean-base') or k in mpi_not_run: continue
                ref = res['clean-base'] if k.startswith('clean-') else b
                if 'err' in ref: viol.append((k, 'ref error ' + ref['err'])); continue
                mult = 2 if k == 'replicate' else 1          # lj units: thermo pe is per atom (norm yes)
                if 'err' in r: msg = r['err']
                elif r['n'] != mult * ref['n']: msg = f'n {r["n"]} != {mult * ref["n"]}'
                elif abs(r['pe'] - ref['pe']) > 1e-9 * max(1, abs(ref['pe'])):
                    msg = f'pe {r["pe"]!r} vs {ref["pe"]!r}'
                    c = k.startswith('clean-')          # which of the two is wrong, and by exactly which pairs?
                    if c not in pairs: pairs[c] = exact_pairs(s, [p for i, p in enumerate(s['x']) if not (c and i in s['known'])])
                    ex = sum(p[0] for p in pairs[c])
                    if explained(r['pe'] - ex, pairs[c], copies=mult) and explained(ref['pe'] - ex, pairs[c]):
                        k5374.append((k, f'{msg}, exact {ex!r}')); continue
                else: continue
                (known if k.startswith('tri') and s['known'] else viol).append((k, msg))
        rec = dict(seed=seed, bnd=s['bnd'], lo=s['lo'], nsplit=s['nsplit'], natoms=len(s['x']), base=b, viol=viol, known=known, known5374=k5374, nknown=len(s['known']), mpi_not_run=mpi_not_run)
        fo.write(json.dumps(rec) + '\n'); fo.flush()
        print(seed, s['bnd'], 'base', b.get('err', b.get('n')), 'viol', len(viol), [v[0] for v in viol][:6], 'known', len(known), 'known5374', len(k5374), flush=True)
        if not viol: shutil.rmtree(d, ignore_errors=True)
