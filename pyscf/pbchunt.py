# Symmetry Hunter for PySCF periodic code (pyscf.pbc).
# The same crystal described in equivalent ways must give the same answers:
#   reduce  : lattice vectors replaced by an equivalent set (unimodular integer combination)
#   shift   : all atoms translated by a constant vector
#   image   : one atom moved by a lattice vector
#   perm    : atoms listed in a different order
#   super   : 2x1x1 supercell -> extensive quantities double
# Quantities: Ewald nuclear repulsion (energy_nuc), Gamma-point overlap / kinetic matrices
# (pbc_intor, lattice sums), and optionally the RHF total energy (GTH pseudopotential, FFTDF).
import json, os, sys, time
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.tools import super_cell

OUT = sys.argv[1] if len(sys.argv) > 1 else 'p.jsonl'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NSYS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
DO_SCF = '--scf' in sys.argv

# Some skewed (but equivalent) cells make PySCF ask for a huge FFT grid (10 GB for one cell on 26 Dec).
# Cap the address space so that cell fails with MemoryError and is recorded as not run, instead of
# exhausting the machine's memory and killing the whole job.
import resource
_cap = int(float(os.environ.get('SH_MEM_GB', '8')) * 2**30)
resource.setrlimit(resource.RLIMIT_AS, (_cap, resource.getrlimit(resource.RLIMIT_AS)[1]))

def rand_lattice(rng):
    L = rng.uniform(3.0, 5.5, 3)
    al, be, ga = np.radians(rng.uniform(65, 115, 3))
    a = np.array([L[0], 0, 0])
    b = L[1] * np.array([np.cos(ga), np.sin(ga), 0])
    cx = np.cos(be); cy = (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz2 = 1 - cx * cx - cy * cy
    if cz2 < 0.05: return None
    c = L[2] * np.array([cx, cy, np.sqrt(cz2)])
    return np.array([a, b, c])

def unimodular(rng, dim=3):
    """Integer matrix with det +-1 mixing only the periodic directions (first dim vectors)."""
    while True:
        M = np.eye(3, dtype=int)
        if dim == 1: return M
        for _ in range(int(rng.integers(1, 7))):
            i, j = rng.choice(dim, 2, replace=False); M[i] += int(rng.choice([-2, -1, 1, 2])) * M[j]
        if abs(round(np.linalg.det(M))) == 1 and np.abs(M).max() <= 6: return M

def make(seed):
    rng = np.random.default_rng(seed)
    while True:
        A = rand_lattice(rng)
        if A is not None: break
    nat = int(rng.integers(1, 4))
    elems = list(rng.choice(['He', 'Ne', 'Be', 'C'], nat)) if nat > 1 else [str(rng.choice(['He', 'Ne']))]
    # keep an even number of electrons for RHF (GTH valence: He 2, Ne 8, Be 2, C 4)
    frac = rng.uniform(0, 1, (nat, 3))
    for _ in range(200):
        X = frac @ A; ok = True
        for i in range(nat):
            for j in range(i):
                d = (frac[i] - frac[j]); d -= np.round(d); d = d @ A
                if np.linalg.norm(d) < 1.6: ok = False
        if ok: break
        frac = rng.uniform(0, 1, (nat, 3))
    dim = int(rng.choice([3, 3, 2]))
    if dim < 3:      # non-periodic directions: orthogonal to the periodic ones, with vacuum
        if dim == 2: A[2] = np.cross(A[0], A[1]) / np.linalg.norm(np.cross(A[0], A[1])) * rng.uniform(36, 40)
        if dim == 1:
            u = A[0] / np.linalg.norm(A[0]); v = np.cross(u, [0.3, 0.4, 0.87]); v /= np.linalg.norm(v); w = np.cross(u, v)
            A[1] = v * rng.uniform(8, 12); A[2] = w * rng.uniform(8, 12)
        frac[:, dim:] = rng.uniform(0.4, 0.6, (nat, 3 - dim))
    img = rng.integers(-1, 2, 3); img[dim:] = 0
    shift = rng.uniform(-3, 3, 3)
    return dict(seed=seed, A=A, X=frac @ A, elems=elems, dim=dim, M=unimodular(rng, dim), shift=shift,
                img=(int(rng.integers(nat)), img), perm=list(rng.permutation(nat)),
                basis=str(rng.choice(['gth-szv', 'gth-dzvp'])))

def build(A, X, elems, basis='gth-szv', dim=3):
    c = gto.Cell(); c.dimension = dim
    c.a = A; c.atom = [[e, tuple(x)] for e, x in zip(elems, X)]
    c.basis = basis; c.pseudo = 'gth-pade'; c.unit = 'A'; c.verbose = 0; c.precision = 1e-10
    c.build()
    return c

def quantities(c, scf_on):
    q = dict(enuc=c.energy_nuc(), S=c.pbc_intor('int1e_ovlp', hermi=1), T=c.pbc_intor('int1e_kin', hermi=1))
    if scf_on:
        mf = scf.RHF(c); mf.conv_tol = 1e-11; mf.verbose = 0
        q['escf'] = mf.kernel(); q['conv'] = bool(mf.converged)
    return q

def aoperm(c, perm):
    """AO index order after permuting atoms."""
    off = c.aoslice_by_atom()
    return np.concatenate([np.arange(off[i, 2], off[i, 3]) for i in perm])

def rel(a, b): return abs(a - b) / max(1.0, abs(b))

with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        s = make(seed); A, X, el = s['A'], s['X'], s['elems']; t0 = time.time()
        rec = dict(seed=seed, elems=el, dim=s['dim'], basis=s['basis'], M=s['M'].tolist(), viol=[], err=None)
        try:
            B, D = s['basis'], s['dim']
            c0 = build(A, X, el, B, D); q0 = quantities(c0, DO_SCF)
            nelec = sum(c0.nelec)
            V = {}
            V['reduce'] = (build(s['M'] @ A, X, el, B, D), None)
            V['shift'] = (build(A, X + s['shift'], el, B, D), None)
            Xi = X.copy(); i, n = s['img']; Xi[i] = Xi[i] + n @ A
            V['image'] = (build(A, Xi, el, B, D), None)
            V['perm'] = (build(A, X[s['perm']], [el[k] for k in s['perm']], B, D), s['perm'])
            for name, (c, perm) in V.items():
                q = quantities(c, DO_SCF)
                idx = aoperm(c0, perm) if perm is not None else np.arange(c0.nao)
                S0, T0 = q0['S'][np.ix_(idx, idx)], q0['T'][np.ix_(idx, idx)]
                dS = np.abs(q['S'] - S0).max(); dT = np.abs(q['T'] - T0).max(); dE = rel(q['enuc'], q0['enuc'])
                bad = dE > 1e-8 or dS > 1e-8 or dT > 1e-7
                d = dict(var=name, dEnuc=dE, dS=dS, dT=dT, enuc=q['enuc'], enuc0=q0['enuc'])
                if DO_SCF:
                    d['dEscf'] = abs(q['escf'] - q0['escf']); bad = bad or d['dEscf'] > 1e-6
                if bad: rec['viol'].append(d)
            sc = super_cell(c0, [2, 1, 1]); es = sc.energy_nuc()
            if rel(es, 2 * q0['enuc']) > 1e-8: rec['viol'].append(dict(var='super', enuc_super=es, twice=2 * q0['enuc']))
        except Exception as e:
            rec['err'] = repr(e)[:300]
        rec['t'] = round(time.time() - t0, 1)
        fo.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n'); fo.flush()
        print(seed, 'dim', s['dim'], s['basis'], el, 'M', s['M'].tolist(), 'viol', [v['var'] for v in rec['viol']], 'err', rec['err'], rec['t'], 's', flush=True)
