"""Symmetry Hunter v0.1 - finds bugs in simulation codes by checking laws every correct simulation must obey.
A random system is run as a 'base' and as transformed 'variants' (moved, renumbered, re-gridded over processors,
different neighbour settings, newton on/off, axes swapped, replicated). Physics says energy and per-atom forces must
be identical up to rounding; any larger difference is a candidate bug. No reference answer is needed."""
import numpy as np, subprocess, os, json, sys, random, shutil, hashlib, time
LMP = os.environ.get('LMP', 'lmp')
POT = os.environ.get('LMPPOT', 'potentials')
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')

# ---------- pair-style library: (style line, coeff lines for ntypes, extra commands, needs charges) ----------
def styles(rng, nt):
    rc = round(rng.uniform(2.0, 4.0), 3)
    pc = lambda f: [f'pair_coeff {i} {j} ' + f(i, j) for i in range(1, nt + 1) for j in range(i, nt + 1)]
    eps = lambda: round(rng.uniform(0.2, 1.5), 3); sig = lambda: round(rng.uniform(0.8, 1.2), 3)
    S = {
     'lj/cut':        (f'pair_style lj/cut {rc}', pc(lambda i, j: f'{eps()} {sig()}'), [], False),
     'lj/cut-shift':  (f'pair_style lj/cut {rc}', pc(lambda i, j: f'{eps()} {sig()}'), ['pair_modify shift yes'], False),
     'lj/cut/coul/cut': (f'pair_style lj/cut/coul/cut {rc}', pc(lambda i, j: f'{eps()} {sig()}'), [], True),
     'buck':          (f'pair_style buck {rc}', pc(lambda i, j: f'{round(rng.uniform(500,2000),1)} {round(rng.uniform(0.2,0.35),3)} {round(rng.uniform(5,30),2)}'), [], False),
     'born':          (f'pair_style born {rc}', pc(lambda i, j: f'{round(rng.uniform(1,10),2)} {round(rng.uniform(0.2,0.4),3)} {sig()} {round(rng.uniform(1,5),2)} {round(rng.uniform(0.1,2),2)}'), [], False),
     'morse':         (f'pair_style morse {rc}', pc(lambda i, j: f'{eps()} {round(rng.uniform(1,3),2)} {sig()}'), [], False),
     'soft':          (f'pair_style soft {rc}', pc(lambda i, j: f'{round(rng.uniform(5,50),2)}'), [], False),
     'yukawa':        (f'pair_style yukawa {round(rng.uniform(0.5,2),2)} {rc}', pc(lambda i, j: f'{round(rng.uniform(1,10),2)}'), [], False),
     'lj96/cut':      (f'pair_style lj96/cut {rc}', pc(lambda i, j: f'{eps()} {sig()}'), [], False),
     'mie/cut':       (f'pair_style mie/cut {rc}', pc(lambda i, j: f'{eps()} {sig()} {round(rng.uniform(10,14),1)} {round(rng.uniform(5,7),1)}'), [], False),
     'gauss':         (f'pair_style gauss {rc}', pc(lambda i, j: f'{round(rng.uniform(-2,2),2)} {round(rng.uniform(0.5,2),2)}'), [], False),
     'beck':          (f'pair_style beck {rc}', pc(lambda i, j: f'{round(rng.uniform(300,500),1)} {round(rng.uniform(0.3,0.5),3)} {round(rng.uniform(0.3,0.6),3)} {round(rng.uniform(1,2),2)} {round(rng.uniform(1e-4,1e-3),5)}'), [], False),
     'lj/smooth/linear': (f'pair_style lj/smooth/linear {rc}', pc(lambda i, j: f'{eps()} {sig()}'), [], False),
     'lj/gromacs':    (f'pair_style lj/gromacs {round(rc*0.8,3)} {rc}', pc(lambda i, j: f'{eps()} {sig()}'), [], False),
     'coul/dsf':      (f'pair_style coul/dsf {round(rng.uniform(0.1,0.3),3)} {rc}', ['pair_coeff * *'], [], True),
     'coul/wolf':     (f'pair_style coul/wolf {round(rng.uniform(0.1,0.3),3)} {rc}', ['pair_coeff * *'], [], True),
     'lj/cut/coul/dsf': (f'pair_style lj/cut/coul/dsf {round(rng.uniform(0.1,0.3),3)} {rc}', pc(lambda i, j: f'{eps()} {sig()}'), [], True),
     'coul/long+ewald': (f'pair_style lj/cut/coul/long {rc}', pc(lambda i, j: f'{eps()} {sig()}'), ['kspace_style ewald 1.0e-10'], True),
     'coul/long+pppm':  (f'pair_style lj/cut/coul/long {rc}', pc(lambda i, j: f'{eps()} {sig()}'), ['kspace_style pppm 1.0e-6'], True),
     'eam':           ('pair_style eam', [f'pair_coeff {i} {i} {POT}/Cu_u3.eam' for i in range(1, nt + 1)], [], False),
     'sw':            ('pair_style sw', ['pair_coeff * * ' + POT + '/Si.sw' + ' Si' * nt], [], False),
     'tersoff':       ('pair_style tersoff', ['pair_coeff * * ' + POT + '/Si.tersoff' + ' Si' * nt], [], False),
    }
    return S

def make_system(seed):
    """Random but physically sane system: atoms on a jittered lattice (no overlaps), some exactly on box faces."""
    rng = random.Random(seed); npr = np.random.default_rng(seed)
    allowed = os.environ.get('SYMHUNT_STYLES'); names = sorted(styles(rng, 1))
    if allowed: names = [n for n in names if n in allowed.split(',')]
    style = rng.choice(names)
    nt = 1 if style in ('eam', 'sw', 'tersoff') else rng.randint(1, 3)
    if style in ('eam',): a = 3.615 / 2 ** 0.5 * 1.0           # Cu nearest-neighbour ~2.556 A
    elif style in ('sw', 'tersoff'): a = 2.35
    else: a = rng.uniform(1.0, 1.25)
    mol = style in ('lj/cut', 'lj/cut/coul/cut', 'coul/long+ewald', 'lj/cut-shift', 'morse') and rng.random() < 0.5
    n = [rng.randint(9, 10) for _ in range(3)] if mol else [rng.randint(3, 6) for _ in range(3)]
    L = np.array(n) * a
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3).astype(float) * a
    g += npr.uniform(-0.12, 0.12, g.shape) * a
    face = npr.random(len(g)) < 0.15                            # put some atoms exactly on a box face (bug-prone)
    g = np.mod(g, L)
    tri = rng.random() < 0.3
    tilt = [round(rng.uniform(-0.45, 0.45) * L[0], 6), round(rng.uniform(-0.45, 0.45) * L[0], 6), round(rng.uniform(-0.45, 0.45) * L[1], 6)] if tri else [0.0, 0.0, 0.0]
    for i in np.flatnonzero(face):                              # only sites already near a face, so no overlaps
        ax = rng.randrange(3)
        if g[i, ax] < 0.5 * a: g[i, ax] = 0.0                   # exactly on the low face
        elif g[i, ax] > L[ax] - 0.5 * a: g[i, ax] = np.nextafter(L[ax], 0.0)   # one rounding step below the high face
    keep = npr.random(len(g)) < rng.uniform(0.7, 1.0); g = g[keep]
    types = npr.integers(1, nt + 1, len(g))
    q = npr.uniform(-1, 1, len(g)); q -= q.mean()
    srng = random.Random(seed * 7 + 1); S = styles(srng, nt)[style]
    bnd = rng.choice(['p p p'] * 6 + ['p p f', 'f p p', 'p s p'])
    if style.startswith('coul/long'): bnd = 'p p p'                # Ewald/PPPM need a periodic box
    v = npr.normal(0, 1, g.shape) * (0.02 if style in ('eam', 'sw', 'tersoff') else 0.3)   # cool enough that no atom escapes
    v -= v.mean(0)
    dyn = rng.random() < 0.5
    topo = None
    if mol:
        tri = False; tilt = [0.0, 0.0, 0.0]
        per = [c == 'p' for c in bnd.split()]
        d = g[:, None, :] - g[None, :, :]
        for k in range(3):
            if per[k]: d[..., k] -= L[k] * np.rint(d[..., k] / L[k])
        r = np.sqrt((d ** 2).sum(-1)); np.fill_diagonal(r, 9e9)
        pairs = [(i, j) for i in range(len(g)) for j in range(i + 1, len(g)) if r[i, j] < 1.2 * a]
        rng.shuffle(pairs); deg = np.zeros(len(g), int); bonds = []
        for i, j in pairs:
            if deg[i] < 2 and deg[j] < 2 and rng.random() < 0.6: bonds.append((i, j)); deg[i] += 1; deg[j] += 1
        nb = {i: [] for i in range(len(g))}
        for i, j in bonds: nb[i].append(j); nb[j].append(i)
        angles = [(nb[j][0], j, nb[j][1]) for j in range(len(g)) if len(nb[j]) == 2]
        dihed = []
        for i, j in bonds:
            for a_ in nb[i]:
                for d_ in nb[j]:
                    if a_ != j and d_ != i and a_ != d_: dihed.append((a_, i, j, d_))
        topo = dict(bonds=bonds, angles=angles, dihedrals=dihed,
                    bstyle=rng.choice(['harmonic 20.0 %.4f' % a, 'morse 5.0 2.0 %.4f' % a]),
                    astyle=rng.choice(['harmonic 10.0 120.0', 'cosine/squared 10.0 120.0']),
                    dstyle=rng.choice(['harmonic 1.0 1 2', 'opls 1.0 0.5 0.2 0.1']),
                    special=rng.choice(['0.0 0.0 0.0', '0.0 0.0 0.5', '0.0 1.0 1.0', '0.5 0.5 0.5']), commcut=round(4.2 * a + 4.5, 3))
    if tri:                                                     # map orthogonal lattice coords -> tilted cell (same fractional coords)
        f = g / L; H = np.array([[L[0], 0, 0], [tilt[0], L[1], 0], [tilt[1], tilt[2], L[2]]])
        g = f @ H
        bnd = 'p p p'                                           # keep triclinic cases fully periodic
    if topo: dyn = False                                       # molecules: static checks only (dynamic runs trip LAMMPS's extent warning)
    return dict(seed=seed, style=style, nt=nt, L=L.tolist(), x=g, types=types, q=q, v=v, dyn=dyn, pair=S, boundary=bnd, tilt=tilt, tri=tri, topo=topo)

def write_data(path, sysd, x, ids, L, lo=(0, 0, 0), perm_axes=(0, 1, 2), v=None, idmap=None):
    with open(path, 'w') as f:
        T = sysd.get('topo')
        f.write('symhunt\n\n%d atoms\n%d atom types\n' % (len(x), sysd['nt']))
        if T: f.write('%d bonds\n1 bond types\n%d angles\n1 angle types\n%d dihedrals\n1 dihedral types\n' % (len(T['bonds']), len(T['angles']), len(T['dihedrals'])))
        f.write('\n')
        for k, ax in enumerate('xyz'):
            f.write('%.17g %.17g %slo %shi\n' % (lo[k], lo[k] + L[perm_axes[k]], ax, ax))
        if sysd.get('tri'): f.write('%.17g %.17g %.17g xy xz yz\n' % tuple(sysd['tilt']))
        f.write('\nMasses\n\n' + ''.join(f'{t} 1.0\n' for t in range(1, sysd['nt'] + 1)) + ('\nAtoms # full\n\n' if T else '\nAtoms # charge\n\n'))
        hi = np.array(lo, float) + np.array(L)[list(perm_axes)]
        for i, (xi, t, qi) in enumerate(zip(x, sysd['types'], sysd['q'])):
            p = xi[list(perm_axes)] + np.array(lo)
            if not sysd.get('tri'): p = np.where(p >= hi, np.nextafter(hi, -np.inf), p)   # keep atoms inside after rounding of lo + x
            if T: f.write('%d 1 %d %.17g %.17g %.17g %.17g\n' % (ids[i], t, qi, p[0], p[1], p[2]))
            else: f.write('%d %d %.17g %.17g %.17g %.17g\n' % (ids[i], t, qi, p[0], p[1], p[2]))
        if T:
            im = idmap if idmap is not None else np.arange(1, len(x) + 1)
            for sec, key in (('Bonds', 'bonds'), ('Angles', 'angles'), ('Dihedrals', 'dihedrals')):
                if T[key]:
                    f.write('\n%s\n\n' % sec)
                    for n_, tup in enumerate(T[key]): f.write('%d 1 %s\n' % (n_ + 1, ' '.join(str(int(im[k])) for k in tup)))
        if v is not None:
            f.write('\nVelocities\n\n')
            for i in range(len(x)):
                vv = v[i][list(perm_axes)]; f.write('%d %.17g %.17g %.17g\n' % (ids[i], vv[0], vv[1], vv[2]))

def variant_input(sysd, data, opts):
    style_line, coeffs, extra, needq = sysd['pair']
    q = '' if needq else 'set group all charge 0.0\n'
    bnd = opts.get('boundary', sysd['boundary'])
    units = 'metal' if sysd['style'] in ('eam', 'sw', 'tersoff') else 'lj'
    dt = 0.0005 if units == 'metal' else 0.002
    dyn = (f'fix nve all nve\ntimestep {dt}\nneigh_modify every 1 delay 0 check yes\nthermo 100\nrun 20 post no\n') if sysd.get('dyn') else ''
    T = sysd.get('topo')
    topo = (f"bond_style {T['bstyle'].split()[0]}\nbond_coeff 1 {' '.join(T['bstyle'].split()[1:])}\n"
            f"angle_style {T['astyle'].split()[0]}\nangle_coeff 1 {' '.join(T['astyle'].split()[1:])}\n"
            f"dihedral_style {T['dstyle'].split()[0]}\ndihedral_coeff 1 {' '.join(T['dstyle'].split()[1:])}\n"
            f"special_bonds lj/coul {T['special']}\ncomm_modify cutoff {T['commcut']}\n") if T else ''
    omp = f"package omp {opts['omp']}\nsuffix omp\n" if opts.get('omp') else ''
    return f"""{omp}units {units}
atom_style {'full' if sysd.get('topo') else 'charge'}
atom_modify map {opts.get('map', 'array')}
boundary {bnd}
{opts.get('processors', '')}
newton {opts.get('newton', 'on')}
read_data {data}
{opts.get('post', '')}
{q}{style_line}
{chr(10).join(coeffs)}
{chr(10).join(extra)}
{topo}neighbor {opts.get('skin', 0.3)} {opts.get('nstyle', 'bin')}
{opts.get('neighmod', '')}
thermo_style custom step pe press
thermo_modify format float %.17g
compute pa all pe/atom
{dyn}dump d all custom 1 forces.dump id fx fy fz c_pa xu yu zu
dump_modify d sort id format float %.17g
run 0 post no
"""

def run(dirn, inp, np_=1, timeout=120):
    os.makedirs(dirn, exist_ok=True); open(f'{dirn}/in.lmp', 'w').write(inp)
    cmd = ([LMP] if np_ == 1 else ['mpirun', '--allow-run-as-root', '--oversubscribe', '-np', str(np_), LMP]) + ['-in', 'in.lmp', '-log', 'log.lammps', '-screen', 'none', '-nocite']
    if np_ > 1 and not shutil.which('mpirun'): return dict(err='INVALID-CONFIG: mpirun not available in this build')
    try: r = subprocess.run(cmd, cwd=dirn, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: return dict(err='timeout')
    log = open(f'{dirn}/log.lammps').read() if os.path.exists(f'{dirn}/log.lammps') else ''
    if np_ > 1 and r.returncode != 0 and 'ERROR' not in log:
        # mpirun itself failed (no LAMMPS error in the log): the case did not run, it is not a result
        return dict(err='MPI-LAUNCH: ' + ' '.join((r.stderr or '').split())[:400])
    if 'ERROR' in log or r.returncode != 0 or not os.path.exists(f'{dirn}/forces.dump'):
        line = next((l for l in log.splitlines() if 'ERROR' in l), (r.stderr or '')[-300:])
        return dict(err=line.strip()[:300])
    if 'extent > half of periodic box' in log or 'Communication cutoff' in log and 'shorter than a bond length' in log:
        return dict(err='INVALID-CONFIG: molecule larger than half the box or comm cutoff too short')
    th = [l.split() for l in log.splitlines() if l.strip().split()[:1] in (['0'], ['20']) and len(l.split()) == 3]
    pe, press = float(th[-1][1]), float(th[-1][2])
    d = np.loadtxt(f'{dirn}/forces.dump', skiprows=9, ndmin=2)
    return dict(pe=pe, press=press, id=d[:, 0].astype(int), f=d[:, 1:4], pa=d[:, 4], xu=d[:, 5:8])
