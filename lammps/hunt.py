"""Run the metamorphic campaign: for each random system, base run + transformed variants; flag any physics violation."""
import numpy as np, random, json, os, sys, shutil, time
from symhunt import make_system, write_data, variant_input, run, WORK
AXP = [(1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)]
def variants(sysd, rng):
    N = len(sysd['x']); L = np.array(sysd['L']); per = [c == 'p' for c in sysd['boundary'].split()]
    V = [('base', {}, dict())]
    perm = np.array(rng.sample(range(N), N))
    V.append(('renumber', {}, dict(order=perm)))
    lo = [rng.uniform(-50, 50) for _ in range(3)]
    V.append(('move-box', {}, dict(lo=lo)))
    if all(per) and not sysd.get('tri'):
        V.append(('translate-wrap', {}, dict(shift=[rng.uniform(0, L[k]) for k in range(3)])))
    if not sysd.get('tri'): V.append(('to-triclinic', dict(post='change_box all triclinic'), {}))
    for grid in ('processors 2 1 1', 'processors 1 1 2', 'processors 1 2 2', 'processors 2 2 1'):
        V.append((grid.replace('processors ', 'np').replace(' ', ''), dict(processors=grid), dict(np=int(np.prod([int(c) for c in grid.split()[1:]])))))
    V += [('omp-1thread', dict(omp=1), {}), ('omp-4threads', dict(omp=4), {}), ('omp-4threads-np2', dict(omp=2, processors='processors 2 1 1'), dict(np=2))]
    V += [('newton-off', dict(newton='off'), {}), ('skin-1.1', dict(skin=1.1), {}), ('nsq', dict(nstyle='nsq'), {}),
          ('map-hash', dict(map='hash'), {}), ('binsize-small', dict(neighmod='neigh_modify binsize 0.7'), {})]
    if not sysd.get('tri'): ax = rng.choice(AXP); V.append(('axes-%d%d%d' % ax, {}, dict(axes=ax)))
    if sysd['style'] == 'coul/long+pppm': V = [v for v in V if not v[0].startswith(('move-box', 'translate', 'axes'))]
    return V
def one(seed, keep=False):
    rng = random.Random(seed + 99); sysd = make_system(seed); N = len(sysd['x']); L = np.array(sysd['L'])
    base_dir = f'{WORK}/{seed}'; shutil.rmtree(base_dir, ignore_errors=True); out = {}; findings = []
    for name, opts, tr in variants(sysd, rng):
        x = sysd['x'].copy(); ids = np.arange(1, N + 1); order = tr.get('order', np.arange(N)); axes = tr.get('axes', (0, 1, 2))
        if 'shift' in tr: x = np.mod(x + np.array(tr['shift']), L)
        s2 = dict(sysd); s2['x'] = x[order]; s2['types'] = sysd['types'][order]; s2['q'] = sysd['q'][order]
        idv = ids[order] if 'order' not in tr else np.arange(1, N + 1)          # renumber: new id k for old atom order[k-1]
        d = f'{base_dir}/{name}'; os.makedirs(d, exist_ok=True)
        if 'axes' in tr: opts = dict(opts, boundary=' '.join(np.array(sysd['boundary'].split())[list(axes)]))
        s2['v'] = sysd['v'][order]
        idmap = np.empty(N, int); idmap[order] = idv
        write_data(f'{d}/data', s2, s2['x'], idv, L, lo=tr.get('lo', (0, 0, 0)), perm_axes=axes, v=s2['v'], idmap=idmap)
        x0 = s2['x'][:, list(axes)] + np.array(tr.get('lo', (0, 0, 0)))   # initial positions in the variant frame, by data order
        r = run(d, variant_input(sysd, 'data', opts), np_=tr.get('np', 1))
        if 'err' in r: out[name] = r; continue
        # map back to base atom index (0..N-1) and base axes
        old = order[r['id'] - 1] if 'order' in tr else r['id'] - 1
        inv = np.argsort(axes)
        F = np.empty((N, 3)); F[old] = r['f'][:, inv]
        PA = np.empty(N); PA[old] = r['pa']
        disp = r['xu'] - x0[r['id'] - 1]                     # data row k has id k (ids written 1..N in data order)
        D = np.empty((N, 3)); D[old] = disp[:, inv]
        out[name] = dict(pe=r['pe'], F=F, PA=PA, D=D)
    b = out.get('base')
    if b is None or 'err' in b: return dict(seed=seed, style=sysd['style'], status='base-failed', err=b.get('err') if b else None)
    mpi_not_run = []
    escale = np.abs(b['PA']).sum() + 1e-12; fscale = np.abs(b['F']).max() + 1e-12
    for name, r in out.items():
        if name == 'base': continue
        if 'err' in r:
            if r['err'].startswith('MPI-LAUNCH'): mpi_not_run.append(name); continue   # mpirun failed: case did not run
            if 'requires newton' in r['err'] or 'requires a half' in r['err'] or 'INVALID-CONFIG' in r['err']: continue   # documented restriction / invalid test
            findings.append(dict(variant=name, kind='error-only-in-variant', msg=r['err'])); continue
        dE = abs(r['PA'].sum() - b['PA'].sum()) / escale; dF = np.abs(r['F'] - b['F']).max() / fscale
        dD = np.abs(r['D'] - b['D']).max() / (np.abs(b['D']).max() + 1e-12) if sysd.get('dyn') else 0.0
        if dE > 1e-8 or dF > 1e-7 or dD > 1e-7:
            worst = int(np.abs(r['F'] - b['F']).max(1).argmax())
            findings.append(dict(variant=name, kind='physics-violation', rel_dE=dE, rel_dF=dF, rel_dD=dD, worst_atom=worst,
                                 worst_pos=sysd['x'][worst].tolist(), pe_base=b['pe'], pe_var=r['pe']))
    if not keep and not findings: shutil.rmtree(base_dir, ignore_errors=True)
    return dict(seed=seed, style=sysd['style'], N=N, L=[float(v) for v in L], boundary=sysd['boundary'], nt=sysd['nt'], dyn=sysd['dyn'], tri=sysd.get('tri'), mol=bool(sysd.get('topo')), status='ok', findings=findings, mpi_not_run=mpi_not_run)
if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2]); outf = sys.argv[3] if len(sys.argv) > 3 else 'results.jsonl'
    for seed in range(a, b):
        t = time.time(); r = one(seed); r['sec'] = round(time.time() - t, 1)
        open(outf, 'a').write(json.dumps(r) + '\n')
        if r.get('findings') or r['status'] != 'ok': print(json.dumps(r)[:600], flush=True)
