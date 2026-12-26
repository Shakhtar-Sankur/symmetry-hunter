# Symmetry Hunter for GROMACS (double precision gmx_d): random systems, transformations that must not change
# energy/forces, plus an exact brute-force reference for plain / shifted Lennard-Jones cut-off.
import json, os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trr import read_trr_forces

GMX = os.environ.get('GMX', 'gmx_d')
OUT = sys.argv[1] if len(sys.argv) > 1 else 'g.jsonl'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NSYS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
WORK = 'gmxwork'
TYPES = {'A': (0.34, 0.99), 'B': (0.30, 0.60)}       # sigma nm, epsilon kJ/mol

def make(seed):
    rng = np.random.default_rng(seed)
    method = rng.choice(['lj-none', 'lj-shift', 'lj-fswitch', 'lj-pswitch', 'rf', 'pme', 'ewald', 'ljpme'])
    rc = float(rng.choice([0.9, 1.0, 1.1, 1.2]))
    tri = rng.random() < 0.4
    for _ in range(100):
        a = rng.uniform(2.6, 4.2, 3)
        box = np.diag(a)
        if tri:
            box[1, 0] = rng.uniform(-.5, .5) * a[0]
            box[2, 0] = rng.uniform(-.5, .5) * a[0]; box[2, 1] = rng.uniform(-.5, .5) * a[1]
        if min(np.diag(box)) > 2.05 * rc: break
    N = int(rng.integers(40, 140)); dmin = 0.30
    inv = np.linalg.inv(box)
    pts = []
    def wrapd(d):
        s = d @ inv; s -= np.round(s); return s @ box
    def ok(p):
        return all(np.linalg.norm(wrapd(p - q)) >= dmin for q in pts)
    # edge atoms: fractional coordinate exactly 0, or 1 ulp below 1, in each direction
    for k in range(3):
        for target in ('zero', 'top'):
            for _ in range(100):
                s = rng.uniform(0.05, 0.95, 3)
                s[k] = 0.0 if target == 'zero' else np.nextafter(1.0, 0.0)
                p = s @ box
                if target == 'top':
                    # make the real-space coordinate lie 1 ulp below the face along the box axis
                    p[k] = np.nextafter(p[k], -np.inf) if k == 2 or not tri else p[k]
                if ok(p): pts.append(p); break
    while len(pts) < N:
        p = rng.uniform(0, 1, 3) @ box
        if ok(p): pts.append(p)
    x = np.array(pts)
    typ = rng.choice(['A', 'B'], len(x))
    if method.startswith('lj-'):
        q = np.zeros(len(x))
    else:
        q = rng.choice([-1.0, 1.0], len(x)) * rng.choice([0.3, 0.5, 1.0])
        if len(x) % 2: q[-1] = 0.0
        q[: len(x) // 2 * 2] = np.abs(q[: len(x) // 2 * 2]) * np.tile([1, -1], len(x) // 2)
        rng.shuffle(q)
    return dict(seed=seed, method=str(method), rc=rc, tri=bool(tri), box=box, x=x, typ=typ, q=q,
                epsrf=float(rng.choice([1.0, 78.0])))

def write(d, s, x, order):
    n = len(order)
    with open(f'{d}/conf.gro', 'w') as f:
        f.write('symhunt\n%d\n' % n)
        for k, i in enumerate(order):
            f.write('%5d%-5s%5s%5d%22.17f%22.17f%22.17f\n' % ((k + 1) % 100000, 'M' + s['typ'][i], s['typ'][i], (k + 1) % 100000, *x[i]))
        B = s['box']
        f.write('%.17g %.17g %.17g 0 0 %.17g 0 %.17g %.17g\n' % (B[0, 0], B[1, 1], B[2, 2], B[1, 0], B[2, 0], B[2, 1]))
    top = '[ defaults ]\n1 2 no 1.0 1.0\n[ atomtypes ]\n' + ''.join(f'{t} 20.0 0.0 A {sg} {ep}\n' for t, (sg, ep) in TYPES.items())
    for t in TYPES:
        for qq in sorted(set(s['q'].tolist())):
            nm = f'M{t}{"p" if qq > 0 else "m" if qq < 0 else "z"}{abs(qq):g}'.replace('.', '')
            top += f'[ moleculetype ]\n{nm} 1\n[ atoms ]\n1 {t} 1 {nm} {t} 1 {qq}\n'
    top += '[ system ]\nsymhunt\n[ molecules ]\n'
    for i in order:
        qq = s['q'][i]; t = s['typ'][i]
        top += f'M{t}{"p" if qq > 0 else "m" if qq < 0 else "z"}{abs(qq):g}'.replace('.', '') + ' 1\n'
    open(f'{d}/topol.top', 'w').write(top)

def mdp(s, nstlist=10, rlist=None, fs=0.10):
    rc = s['rc']; m = s['method']
    L = ['integrator=md', 'nsteps=0', 'dt=0.001', 'cutoff-scheme=Verlet', f'nstlist={nstlist}',
         'verlet-buffer-tolerance=-1', f'rlist={rlist or rc + 0.1}', f'rvdw={rc}', f'rcoulomb={rc}',
         'DispCorr=no', 'nstcalcenergy=1', 'nstenergy=1', 'nstfout=1', 'pbc=xyz', 'comm-mode=None']
    L += {'lj-none': ['vdwtype=cut-off', 'vdw-modifier=None', 'coulombtype=cut-off'],
          'lj-shift': ['vdwtype=cut-off', 'vdw-modifier=Potential-shift', 'coulombtype=cut-off'],
          'lj-fswitch': ['vdwtype=cut-off', 'vdw-modifier=Force-switch', f'rvdw-switch={rc - 0.3}', 'coulombtype=cut-off'],
          'lj-pswitch': ['vdwtype=cut-off', 'vdw-modifier=Potential-switch', f'rvdw-switch={rc - 0.3}', 'coulombtype=cut-off'],
          'rf': ['vdwtype=cut-off', 'coulombtype=reaction-field', f'epsilon-rf={s["epsrf"]}'],
          'pme': ['vdwtype=cut-off', 'coulombtype=PME', 'fourierspacing=0.10', 'ewald-rtol=1e-6', 'pme-order=6'],
          'ewald': ['vdwtype=cut-off', 'coulombtype=Ewald', 'fourierspacing=0.10', 'ewald-rtol=1e-6'],
          'ljpme': ['vdwtype=PME', 'coulombtype=PME', 'fourierspacing=0.10', 'ewald-rtol=1e-6', 'ewald-rtol-lj=1e-4', 'pme-order=6']}[m]
    L = [l.replace('fourierspacing=0.10', f'fourierspacing={fs}') for l in L]
    return '\n'.join(L) + '\n'

def run(d, s, x, order, mdrun_args, mdp_kw={}):
    os.makedirs(d, exist_ok=True); write(d, s, x, order)
    open(f'{d}/grompp.mdp', 'w').write(mdp(s, **mdp_kw))
    r = subprocess.run([GMX, 'grompp', '-f', 'grompp.mdp', '-c', 'conf.gro', '-p', 'topol.top', '-o', 't.tpr', '-maxwarn', '10'],
                       cwd=d, capture_output=True, text=True)
    if r.returncode:
        full = r.stdout + r.stderr
        if 'cut-off length is longer' in full: return dict(err='grompp: cut-off length is longer than half the box (invalid test input)')
        return dict(err='grompp: ' + ' '.join(full.split('Fatal error:')[-1].split()[:40]))
    r = subprocess.run([GMX, 'mdrun', '-s', 't.tpr', '-deffnm', 't', *mdrun_args], cwd=d, capture_output=True, text=True, timeout=300)
    if r.returncode: return dict(err='mdrun: ' + ' '.join((r.stdout + r.stderr).split('Fatal error:')[-1].split()[:40]))
    e = subprocess.run([GMX, 'energy', '-f', 't.edr', '-o', 'e.xvg', '-dp'], cwd=d, input='Potential\n', capture_output=True, text=True)
    pot = float([l for l in open(f'{d}/e.xvg') if not l.startswith(('#', '@'))][-1].split()[1])
    B, X, F = read_trr_forces(f'{d}/t.trr')
    Fo = np.zeros_like(F); Fo[np.array(order)] = F                    # back to original atom order
    return dict(pot=pot, f=Fo)

def exact_lj(s):
    """Brute-force LJ (Lorentz-Berthelot), sum over all images within rc, strict r < rc."""
    x, box, rc = s['x'], s['box'], s['rc']
    sg = np.array([TYPES[t][0] for t in s['typ']]); ep = np.array([TYPES[t][1] for t in s['typ']])
    shifts = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]) @ box
    E = 0.0; F = np.zeros_like(x); n = len(x)
    for i in range(n):
        for j in range(i, n):
            d = x[i] - x[j] + shifts                                # all images of j
            r2 = (d * d).sum(1)
            m = (r2 < rc * rc) & (r2 > 0)
            if not m.any(): continue
            s_ = 0.5 * (sg[i] + sg[j]); e_ = np.sqrt(ep[i] * ep[j])
            c6, c12 = 4 * e_ * s_ ** 6, 4 * e_ * s_ ** 12
            r2m = r2[m]; ir6 = 1 / r2m ** 3
            v = c12 * ir6 * ir6 - c6 * ir6
            if s['method'] == 'lj-shift': v = v - (c12 / rc ** 12 - c6 / rc ** 6)
            w = 0.5 if i == j else 1.0
            E += w * v.sum()
            fs = (12 * c12 * ir6 * ir6 - 6 * c6 * ir6) / r2m
            fv = (fs[:, None] * d[m]).sum(0)
            if i != j: F[i] += fv; F[j] -= fv
    return E, F

def cmp(a, b, tolE=1e-9, tolF=1e-7):
    dE = abs(a['pot'] - b['pot']) / max(1.0, abs(b['pot']))
    dF = np.abs(a['f'] - b['f']).max() / max(1.0, np.abs(b['f']).max())
    return dE, dF, (dE > tolE or dF > tolF)

def wrap(x, box):
    s = x @ np.linalg.inv(box); s -= np.floor(s); return s @ box

os.makedirs(WORK, exist_ok=True)
with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        s = make(seed); rng = np.random.default_rng(seed + 10**6)
        d0 = f'{WORK}/{seed}'; shutil.rmtree(d0, ignore_errors=True)
        ident = list(range(len(s['x'])))
        base = run(f'{d0}/base', s, s['x'], ident, ['-nt', '1'])
        rec = dict(seed=seed, method=s['method'], rc=s['rc'], tri=s['tri'], n=len(s['x']), box=s['box'].tolist(), viol=[], skip=[], known=[])
        if 'err' in base:
            rec['base_err'] = base['err']; fo.write(json.dumps(rec) + '\n'); fo.flush()
            print(seed, s['method'], 'BASE ERR', base['err'][:120], flush=True); continue
        perm = list(rng.permutation(len(s['x'])))
        shift = rng.uniform(-3, 3, 3)
        img = s['x'] + (rng.integers(-1, 2, (len(s['x']), 3)) @ s['box'])
        V = {'renumber': (s['x'], perm, ['-nt', '1'], {}),
             'translate': (wrap(s['x'] + shift, s['box']), ident, ['-nt', '1'], {}),
             'image-shift': (img, ident, ['-nt', '1'], {}),
             'omp4': (s['x'], ident, ['-ntmpi', '1', '-ntomp', '4'], {}),
             'nstlist40': (s['x'], ident, ['-nt', '1'], dict(nstlist=40, rlist=s['rc'] + 0.15)),
             'dd2x': (s['x'], ident, ['-ntmpi', '2', '-ntomp', '1', '-dd', '2', '1', '1', '-npme', '0'], {}),
             'dd2z': (s['x'], ident, ['-ntmpi', '2', '-ntomp', '1', '-dd', '1', '1', '2', '-npme', '0'], {}),
             'dd4': (s['x'], ident, ['-ntmpi', '4', '-ntomp', '1', '-npme', '0'], {}),
             'dd2x-translate': (wrap(s['x'] + shift, s['box']), ident, ['-ntmpi', '2', '-ntomp', '1', '-dd', '2', '1', '1', '-npme', '0'], {})}
        if s['method'] == 'ewald':                      # plain Ewald is single-rank only (documented)
            V = {k: v for k, v in V.items() if not k.startswith('dd')}
        if s['method'] in ('pme', 'ljpme'):
            V['dd2-pme1'] = (s['x'], ident, ['-ntmpi', '3', '-ntomp', '1', '-npme', '1', '-dd', '2', '1', '1'], {})
        fine = None
        for name, (xx, order, args, kw) in V.items():
            r = run(f'{d0}/{name}', s, xx, order, args, kw)
            if 'err' in r:
                (rec['skip'] if any(k in r['err'] for k in ('decomposition', 'too small', 'ranks', 'cell size', 'domain', 'cut-off length is longer')) else rec['viol']).append((name, r['err'][:300]))
                continue
            grid = s['method'] in ('pme', 'ljpme') and 'translate' in name or s['method'] in ('pme', 'ljpme') and name == 'image-shift'
            dE, dF, bad = cmp(r, base, *( (1e-5, 1e-3) if grid else (1e-9, 1e-7) ))
            if bad and grid:
                # PME is translation invariant only up to its grid error: repeat on a grid twice as fine.
                # Grid error falls by orders of magnitude; a real bug does not.
                if fine is None: fine = run(f'{d0}/base-fine', s, s['x'], ident, ['-nt', '1'], dict(fs=0.05))
                rf = run(f'{d0}/{name}-fine', s, xx, order, args, dict(kw, fs=0.05))
                if 'err' not in rf and 'err' not in fine:
                    dE2, dF2, bad = cmp(rf, fine, 1e-6, 1e-4)
                    if bad: dE, dF = dE2, dF2
            if bad:
                known = s['method'] == 'ewald' and s['tri'] and name in ('translate', 'image-shift')
                rec['known' if known else 'viol'].append((name, f'dE {dE:.3g} dF {dF:.3g}'))
        if s['method'] in ('lj-none', 'lj-shift'):
            E, F = exact_lj(s)
            dE, dF, bad = cmp(base, dict(pot=E, f=F))
            rec['exact'] = (dE, dF)
            if bad: rec['viol'].append(('exact', f'dE {dE:.3g} dF {dF:.3g} gmx {base["pot"]!r} exact {E!r}'))
        fo.write(json.dumps(rec) + '\n'); fo.flush()
        print(seed, s['method'], 'tri' if s['tri'] else 'ortho', 'n', len(s['x']), 'viol', [v[0] for v in rec['viol']], 'skip', [v[0] for v in rec['skip']], 'known', [v[0] for v in rec['known']], rec.get('exact', ''), flush=True)
        if not rec['viol']: shutil.rmtree(d0, ignore_errors=True)
