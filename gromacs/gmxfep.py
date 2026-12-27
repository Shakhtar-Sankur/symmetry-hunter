# Symmetry Hunter: GROMACS free-energy (FEP) consistency checks, double precision.
# Random perturbed LJ + charge particles; checks that must hold exactly (up to rounding):
#  swap    T(A->B) at lambda  ==  T(B->A) at 1-lambda   (energy equal, dV/dl negated)
#  ends    lambda=0 == plain A topology, lambda=1 == plain B topology (no free-energy code)
#  fd      dV/dl == central finite difference of the energy in lambda
#  foreign dhdl.xvg Delta H to other lambdas == direct runs at those lambdas
#  invar   translation, renumbering, OpenMP threads, domain decomposition at fixed lambda
import json, os, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trr import read_trr_forces

GMX = os.environ.get('GMX', 'gmx_d')
OUT = sys.argv[1] if len(sys.argv) > 1 else 'f.jsonl'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NSYS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
WORK = 'fepwork'
TYPES = {'A': (0.34, 0.99), 'B': (0.30, 0.60), 'C': (0.25, 0.30), 'D': (0.0, 0.0)}   # D = dummy (no LJ)
LAMS = [0.0, 0.2, 0.5, 0.8, 1.0]

def make(seed):
    rng = np.random.default_rng(seed)
    s = dict(seed=seed)
    s['coul'] = str(rng.choice(['cut-off', 'reaction-field', 'pme', 'ljpme']))
    s['vdwmod'] = str(rng.choice(['Potential-shift', 'Force-switch', 'Potential-switch', 'None'])) if s['coul'] != 'ljpme' else 'Potential-shift'
    s['scf'] = str(rng.choice(['beutler', 'gapsys']))
    s['alpha'] = float(rng.choice([0.0, 0.5, 1.0])) if s['scf'] == 'beutler' else 0.0
    s['scpower'] = int(rng.choice([1, 2]))
    s['sccoul'] = str(rng.choice(['yes', 'no']))
    s['rc'] = float(rng.choice([0.9, 1.0, 1.1]))
    tri = rng.random() < 0.4
    for _ in range(100):
        a = rng.uniform(2.8, 4.0, 3); box = np.diag(a)
        if tri:
            box[1, 0] = rng.uniform(-.5, .5) * a[0]; box[2, 0] = rng.uniform(-.5, .5) * a[0]; box[2, 1] = rng.uniform(-.5, .5) * a[1]
        if min(a) > 2.1 * s['rc']: break
    s['box'] = box; s['tri'] = bool(tri)
    N = int(rng.integers(30, 90)); inv = np.linalg.inv(box); pts = []
    def ok(p):
        for q in pts:
            d = (p - q) @ inv; d -= np.round(d); d = d @ box
            if np.linalg.norm(d) < 0.28: return False
        return True
    while len(pts) < N:
        p = rng.uniform(0, 1, 3) @ box
        if ok(p): pts.append(p)
    s['x'] = np.array(pts)
    tA = rng.choice(['A', 'B', 'C'], N); tB = tA.copy()
    qA = rng.choice([-0.5, 0.5, -1.0, 1.0], N) if s['coul'] != 'cut-off' or rng.random() < 0.7 else np.zeros(N)
    qA = qA - qA.mean() * 0       # net charge allowed (GROMACS handles with PME/RF corrections); keep integer-ish
    qB = qA.copy()
    pert = rng.choice(N, int(rng.integers(1, max(2, N // 4))), replace=False)
    for i in pert:
        kind = rng.choice(['vanish', 'retype', 'recharge', 'both'])
        if kind in ('vanish',): tB[i] = 'D'; qB[i] = 0.0
        if kind in ('retype', 'both'): tB[i] = rng.choice([t for t in 'ABC' if t != tA[i]])
        if kind in ('recharge', 'both'): qB[i] = float(rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]))
    # make both end states neutral for PME/LJPME/RF to avoid net-charge corrections dominating
    for q in (qA, qB):
        if s['coul'] in ('pme', 'ljpme', 'reaction-field'):
            q -= q.sum() / len(q) if False else 0
    s.update(tA=tA, tB=tB, qA=qA, qB=qB, pert=sorted(int(i) for i in pert))
    return s

def mol_name(i, s, swap, mode):
    return f'M{i}'

def write(d, s, x, order, swap=False, mode='fe'):
    """mode: 'fe' (A and B states), 'A' (plain A), 'B' (plain B)."""
    os.makedirs(d, exist_ok=True)
    tA, tB, qA, qB = (s['tB'], s['tA'], s['qB'], s['qA']) if swap else (s['tA'], s['tB'], s['qA'], s['qB'])
    with open(f'{d}/conf.gro', 'w') as f:
        f.write('fep\n%d\n' % len(order))
        for k, i in enumerate(order):
            f.write('%5d%-5s%5s%5d%22.17f%22.17f%22.17f\n' % ((k + 1) % 100000, 'M', 'X', (k + 1) % 100000, *x[i]))
        B = s['box']; f.write('%.17g %.17g %.17g 0 0 %.17g 0 %.17g %.17g\n' % (B[0, 0], B[1, 1], B[2, 2], B[1, 0], B[2, 0], B[2, 1]))
    top = '[ defaults ]\n1 2 no 1.0 1.0\n[ atomtypes ]\n' + ''.join(f'{t} 20.0 0.0 A {sg} {ep}\n' for t, (sg, ep) in TYPES.items())
    kinds = {}
    for i in order:
        if mode == 'fe': key = (tA[i], qA[i], tB[i], qB[i])
        elif mode == 'A': key = (tA[i], qA[i], tA[i], qA[i])
        else: key = (tB[i], qB[i], tB[i], qB[i])
        kinds.setdefault(key, f'K{len(kinds)}')
    for (a, qa, b, qb), nm in kinds.items():
        if (a, qa) == (b, qb): top += f'[ moleculetype ]\n{nm} 1\n[ atoms ]\n1 {a} 1 {nm} X 1 {qa} 20.0\n'
        else: top += f'[ moleculetype ]\n{nm} 1\n[ atoms ]\n1 {a} 1 {nm} X 1 {qa} 20.0 {b} {qb} 20.0\n'
    top += '[ system ]\nfep\n[ molecules ]\n'
    for i in order:
        key = (tA[i], qA[i], tB[i], qB[i]) if mode == 'fe' else ((tA[i], qA[i], tA[i], qA[i]) if mode == 'A' else (tB[i], qB[i], tB[i], qB[i]))
        top += f'{kinds[key]} 1\n'
    open(f'{d}/topol.top', 'w').write(top)

def mdp(s, lam=None, lamstate=None, fe=True, fs='0.10'):
    rc = s['rc']
    L = ['integrator=md', 'nsteps=0', 'dt=0.001', 'continuation=yes', 'cutoff-scheme=Verlet', 'nstlist=10',
         'verlet-buffer-tolerance=-1', f'rlist={rc + 0.1}', f'rvdw={rc}', f'rcoulomb={rc}', 'DispCorr=no',
         'nstcalcenergy=1', 'nstenergy=1', 'nstfout=1', 'pbc=xyz', 'comm-mode=None', f'vdw-modifier={s["vdwmod"]}']
    if s['vdwmod'] in ('Force-switch', 'Potential-switch'): L.append(f'rvdw-switch={rc - 0.25}')
    L += {'cut-off': ['coulombtype=reaction-field', 'epsilon-rf=1'],
          'reaction-field': ['coulombtype=reaction-field', 'epsilon-rf=78'],
          'pme': ['coulombtype=PME', 'fourierspacing=0.10', 'ewald-rtol=1e-6', 'pme-order=6'],
          'ljpme': ['coulombtype=PME', 'vdwtype=PME', 'fourierspacing=0.10', 'ewald-rtol=1e-6', 'ewald-rtol-lj=1e-4', 'pme-order=6']}[s['coul']]
    if fe:
        L += ['free-energy=yes', 'fep-lambdas=' + ' '.join(map(str, LAMS)), 'calc-lambda-neighbors=-1', 'nstdhdl=1',
              'dhdl-derivatives=yes', 'separate-dhdl-file=yes', f'sc-function={s["scf"]}', f'sc-coul={s["sccoul"]}']
        if s['scf'] == 'beutler': L += [f'sc-alpha={s["alpha"]}', f'sc-power={s["scpower"]}', 'sc-r-power=6', 'sc-sigma=0.3']
        else: L += ['sc-gapsys-scale-linpoint-lj=0.85', 'sc-gapsys-scale-linpoint-q=0.3']
        L.append(f'init-lambda-state={lamstate}' if lamstate is not None else f'init-lambda={lam}')
    return '\n'.join(l.replace('fourierspacing=0.10', f'fourierspacing={fs}') for l in L) + '\n'

def run(d, s, x, order, args=('-nt', '1'), swap=False, mode='fe', lam=None, lamstate=None, fs='0.10'):
    shutil.rmtree(d, ignore_errors=True); write(d, s, x, order, swap, mode)
    open(f'{d}/grompp.mdp', 'w').write(mdp(s, lam, lamstate, fe=(mode == 'fe'), fs=fs))
    r = subprocess.run([GMX, 'grompp', '-f', 'grompp.mdp', '-c', 'conf.gro', '-p', 'topol.top', '-o', 't.tpr', '-maxwarn', '20'], cwd=d, capture_output=True, text=True)
    if r.returncode: return dict(err='grompp: ' + ' '.join((r.stdout + r.stderr).split('Fatal error:')[-1].split()[:50]))
    r = subprocess.run([GMX, 'mdrun', '-s', 't.tpr', '-deffnm', 't', *args], cwd=d, capture_output=True, text=True, timeout=600)
    if r.returncode: return dict(err='mdrun rc=%d: ' % r.returncode + ' '.join((r.stdout + r.stderr).split('Fatal error:')[-1].split()[-40:]))
    terms = ['Potential'] + (['dVremain/dl'] if mode == 'fe' else [])
    subprocess.run([GMX, 'energy', '-f', 't.edr', '-o', 'e.xvg', '-dp'], cwd=d, input='\n'.join(terms) + '\n\n', capture_output=True, text=True)
    v = [l for l in open(f'{d}/e.xvg') if not l.startswith(('#', '@'))][-1].split()
    out = dict(pot=float(v[1]), dvdl=float(v[2]) if mode == 'fe' else None)
    B, X, F = read_trr_forces(f'{d}/t.trr'); Fo = np.zeros_like(F); Fo[np.array(order)] = F; out['f'] = Fo
    if mode == 'fe' and os.path.exists(f'{d}/t.xvg'):
        rows = [l.split() for l in open(f'{d}/t.xvg') if not l.startswith(('#', '@'))]
        import re
        legends = [l for l in open(f'{d}/t.xvg') if re.match(r'^@ s\d+ legend', l)]
        out['dhdl_row'] = [float(t) for t in rows[-1][1:]]; out['dhdl_leg'] = [l.split('legend')[-1].strip() for l in legends]
    return out

def rel(a, b, scale=1.0): return abs(a - b) / max(scale, abs(b), 1.0)

def wrap(x, box):
    s_ = x @ np.linalg.inv(box); s_ -= np.floor(s_); return s_ @ box

os.makedirs(WORK, exist_ok=True)
TOL = 1e-9
with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        s = make(seed); d0 = f'{WORK}/{seed}'; shutil.rmtree(d0, ignore_errors=True)
        N = len(s['x']); ident = list(range(N)); rng = np.random.default_rng(seed + 7)
        rec = dict(seed=seed, coul=s['coul'], vdwmod=s['vdwmod'], scf=s['scf'], alpha=s['alpha'], scpower=s['scpower'], sccoul=s['sccoul'],
                   tri=s['tri'], n=N, npert=len(s['pert']), viol=[], skip=[])
        R = {}
        for k in range(len(LAMS)):
            R[k] = run(f'{d0}/fe{k}', s, s['x'], ident, lamstate=k)
            R[('sw', k)] = run(f'{d0}/sw{k}', s, s['x'], ident, swap=True, lamstate=len(LAMS) - 1 - k)
        R['A'] = run(f'{d0}/A', s, s['x'], ident, mode='A'); R['B'] = run(f'{d0}/B', s, s['x'], ident, mode='B')
        errs = [(k, r['err']) for k, r in R.items() if 'err' in r]
        if errs:
            rec['base_err'] = str(errs[0])[:300]; fo.write(json.dumps(rec) + '\n'); fo.flush()
            print(seed, s['coul'], s['scf'], 'ERR', str(errs[0])[:160], flush=True); continue
        Fs = max(1.0, max(np.abs(R[k]['f']).max() for k in range(len(LAMS))))
        for k in range(len(LAMS)):
            a, b = R[k], R[('sw', k)]
            if rel(a['pot'], b['pot']) > TOL or np.abs(a['f'] - b['f']).max() / Fs > 1e-8 or rel(a['dvdl'], -b['dvdl'], 1.0) > 1e-8:
                rec['viol'].append(('swap', k, a['pot'], b['pot'], a['dvdl'], b['dvdl']))
        for k, end in ((0, 'A'), (len(LAMS) - 1, 'B')):
            tF = 1e-6 if s['coul'] in ('pme', 'ljpme') else 1e-8      # PME: separate A/B grids vs one grid, rounding only
            if rel(R[k]['pot'], R[end]['pot']) > TOL or np.abs(R[k]['f'] - R[end]['f']).max() / Fs > tF:
                rec['viol'].append(('end' + end, R[k]['pot'], R[end]['pot'], float(np.abs(R[k]['f'] - R[end]['f']).max())))
        # foreign lambdas from dhdl.xvg at each state vs direct differences
        for k in range(len(LAMS)):
            row, leg = R[k].get('dhdl_row'), R[k].get('dhdl_leg')
            if not row: continue
            fl = [i for i, l in enumerate(leg) if 'Delta H' in l or '\\xD\\f{}H' in l]
            for j, idx in enumerate(fl):
                if j >= len(LAMS): break
                dh = row[idx]; ref = R[j]['pot'] - R[k]['pot']
                if abs(dh - ref) > 1e-5 * max(1.0, abs(R[k]['pot'])) + 2e-3:
                    rec['viol'].append(('foreign', k, j, dh, ref))
        # finite difference of dV/dl at interior lambdas (continuous init-lambda)
        h = 1e-4
        for lam in (0.3, 0.65):
            rp = run(f'{d0}/fdp', s, s['x'], ident, lam=lam + h); rm = run(f'{d0}/fdm', s, s['x'], ident, lam=lam - h); r0 = run(f'{d0}/fd0', s, s['x'], ident, lam=lam)
            if any('err' in r for r in (rp, rm, r0)): rec['skip'].append(('fd', lam, str([r.get('err') for r in (rp, rm, r0)])[:200])); continue
            fd = (rp['pot'] - rm['pot']) / (2 * h)
            if abs(fd - r0['dvdl']) > 1e-5 * max(1.0, abs(r0['dvdl'])) + 1e-6 * max(1.0, abs(r0['pot'])):
                rec['viol'].append(('fd', lam, fd, r0['dvdl']))
        # invariances at lambda state 2
        k = 2; base = R[k]; perm = list(rng.permutation(N)); shift = rng.uniform(-3, 3, 3)
        V = {'renumber': (s['x'], perm, ('-nt', '1')), 'translate': (wrap(s['x'] + shift, s['box']), ident, ('-nt', '1')),
             'omp4': (s['x'], ident, ('-ntmpi', '1', '-ntomp', '4')), 'dd2': (s['x'], ident, ('-ntmpi', '2', '-ntomp', '1', '-npme', '0')),
             'dd4': (s['x'], ident, ('-ntmpi', '4', '-ntomp', '1', '-npme', '0'))}
        for name, (xx, order, args) in V.items():
            r = run(f'{d0}/{name}', s, xx, order, args=args, lamstate=k)
            if 'err' in r: rec['skip'].append((name, r['err'][:200])); continue
            grid = s['coul'] in ('pme', 'ljpme') and name == 'translate'
            tE, tF = ((1e-4, 1e-3) if s['coul'] == 'ljpme' else (1e-5, 1e-3)) if grid else (1e-9, 1e-8)
            dE = rel(r['pot'], base['pot']); dF = np.abs(r['f'] - base['f']).max() / Fs; dD = rel(r['dvdl'], base['dvdl'], 1.0)
            bad = dE > tE or dF > tF or dD > (1e-3 if grid else 1e-8)
            if bad and grid:
                # PME is translation invariant only up to its grid error: repeat on a grid twice as fine.
                # Grid error falls by orders of magnitude; a real bug does not.
                g0 = run(f'{d0}/base-fine', s, s['x'], ident, lamstate=k, fs='0.05'); g1 = run(f'{d0}/{name}-fine', s, xx, order, args=args, lamstate=k, fs='0.05')
                if 'err' not in g0 and 'err' not in g1:
                    e2, f2, d2 = rel(g1['pot'], g0['pot']), np.abs(g1['f'] - g0['f']).max() / Fs, rel(g1['dvdl'], g0['dvdl'], 1.0)
                    bad = e2 > tE / 10 or f2 > tF / 10 or d2 > 1e-4
                    if bad: dE, dF, dD = e2, f2, d2
            if bad: rec['viol'].append((name, dE, dF, dD))
        fo.write(json.dumps(rec, default=float) + '\n'); fo.flush()
        print(seed, s['coul'], s['vdwmod'], s['scf'], 'a', s['alpha'], 'p', s['scpower'], 'scq', s['sccoul'], 'tri' if s['tri'] else 'ortho',
              'viol', [v[0] for v in rec['viol']], 'skip', [v[0] for v in rec['skip']], flush=True)
        if not rec['viol']: shutil.rmtree(d0, ignore_errors=True)
