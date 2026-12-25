# Physics-rule certification for MODFLOW 6 (USGS groundwater model).
# Random steady-state confined models (linear physics), then transformations with known exact answers:
#   mirror     : reverse the column order of every input -> heads mirrored
#   transpose  : swap rows and columns (and delr/delc) -> heads transposed
#   scale      : multiply every stress and every fixed head by c -> heads scale by c
#   superpose  : h(A+B) = h(A) + h(B) - h(0)   (stress sets A, B; fixed heads common)
#   wellorder  : wells listed in a different order -> identical heads
#   wellsplit  : one well split into two half-rate wells in the same cell -> identical heads
#   solver     : BICGSTAB instead of CG -> identical heads (to solver tolerance)
#   budget     : percent discrepancy of the water budget ~ 0
import json, os, shutil, subprocess, sys
import numpy as np
import flopy

HERE = os.path.dirname(os.path.abspath(__file__))
MF6 = os.environ.get('MF6', os.path.join(HERE, 'bin', 'mf6'))
OUT = sys.argv[1] if len(sys.argv) > 1 else 'mf6.jsonl'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NSYS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
WORK = os.path.join(os.getcwd(), 'mf6work')
TOL = 1e-7          # relative to the head range

def model(seed):
    rng = np.random.default_rng(seed)
    nlay, nrow, ncol = int(rng.integers(1, 4)), int(rng.integers(4, 22)), int(rng.integers(4, 22))
    delr = rng.uniform(10, 200, ncol); delc = rng.uniform(10, 200, nrow)
    top = 100.0; thick = rng.uniform(5, 40, nlay); botm = top - np.cumsum(thick)
    k = np.exp(rng.normal(np.log(10), 1.2, (nlay, nrow, ncol)))
    k33 = k * rng.uniform(0.05, 1.0)
    idomain = np.ones((nlay, nrow, ncol), int)
    if rng.random() < 0.4:                                     # some inactive cells
        m = rng.random((nrow, ncol)) < 0.08; idomain[:, m] = 0
    chd = []
    for r in range(nrow):                                       # fixed heads on the left and right edges
        for c, h in ((0, rng.uniform(40, 60)), (ncol - 1, rng.uniform(20, 40))):
            if idomain[0, r, c]: chd.append(((0, r, c), float(h)))
    act = [(l, r, c) for l in range(nlay) for r in range(nrow) for c in range(1, ncol - 1) if idomain[l, r, c]]
    def stress():
        wel = [(act[i], float(rng.uniform(-500, 200))) for i in rng.choice(len(act), int(rng.integers(1, 6)), replace=False)]
        rch = rng.uniform(0, 2e-3, (nrow, ncol)) * (rng.random() < 0.7)
        return dict(wel=wel, rch=rch)
    return dict(seed=seed, nlay=nlay, nrow=nrow, ncol=ncol, delr=delr, delc=delc, top=top, botm=botm, k=k, k33=k33,
                idomain=idomain, chd=chd, A=stress(), B=stress(), solver='CG')

def run(m, st, chd_scale=1.0, tag='x', wel_order=None, split=False, solver='CG'):
    d = os.path.join(WORK, f"{m['seed']}_{tag}"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    sim = flopy.mf6.MFSimulation(sim_name='s', sim_ws=d, exe_name=MF6, verbosity_level=0)
    sim.simulation_data.float_precision = 17; sim.simulation_data.float_characters = 26   # write inputs at full double precision
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)])
    flopy.mf6.ModflowIms(sim, complexity='SIMPLE', outer_dvclose=1e-10, inner_dvclose=1e-10, rcloserecord=[1e-6, 'strict'],
                         outer_maximum=200, inner_maximum=2000, linear_acceleration=solver)
    g = flopy.mf6.ModflowGwf(sim, modelname='g', save_flows=True)
    flopy.mf6.ModflowGwfdis(g, nlay=m['nlay'], nrow=m['nrow'], ncol=m['ncol'], delr=m['delr'], delc=m['delc'],
                            top=m['top'], botm=m['botm'], idomain=m['idomain'])
    flopy.mf6.ModflowGwfic(g, strt=50.0 * chd_scale)
    flopy.mf6.ModflowGwfnpf(g, icelltype=0, k=m['k'], k33=m['k33'])          # confined: linear problem
    flopy.mf6.ModflowGwfchd(g, stress_period_data=[[cell, h * chd_scale] for cell, h in m['chd']])
    wel = list(st['wel'])
    if wel_order is not None: wel = [wel[i] for i in wel_order]
    if split and wel: wel = [(wel[0][0], wel[0][1] / 2), (wel[0][0], wel[0][1] / 2)] + wel[1:]
    if wel: flopy.mf6.ModflowGwfwel(g, stress_period_data=[[c, q] for c, q in wel])
    if np.any(st['rch']): flopy.mf6.ModflowGwfrcha(g, recharge=st['rch'])
    flopy.mf6.ModflowGwfoc(g, head_filerecord='g.hds', budget_filerecord='g.cbc', saverecord=[('HEAD', 'ALL'), ('BUDGET', 'ALL')])
    sim.write_simulation(silent=True)
    r = subprocess.run([MF6], cwd=d, capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(HERE, 'lib')))
    lst = open(os.path.join(d, 'g.lst')).read() if os.path.exists(os.path.join(d, 'g.lst')) else ''
    if r.returncode or 'Normal termination' not in r.stdout:
        return dict(err=(r.stdout + r.stderr)[-300:])
    h = flopy.utils.HeadFile(os.path.join(d, 'g.hds')).get_data()
    disc = None
    for line in lst.splitlines():
        if 'PERCENT DISCREPANCY' in line:
            try: disc = float(line.split('=')[-1].split()[0])
            except ValueError: pass
    shutil.rmtree(d, ignore_errors=True)
    return dict(h=np.where(m['idomain'] > 0, h, np.nan), disc=disc)

def mirror(m):
    m2 = dict(m); f = lambda a: a[..., ::-1].copy()
    m2.update(delr=m['delr'][::-1].copy(), k=f(m['k']), k33=f(m['k33']), idomain=f(m['idomain']))
    nc = m['ncol']; m2['chd'] = [((l, r, nc - 1 - c), h) for (l, r, c), h in m['chd']]
    for s in ('A', 'B'):
        m2[s] = dict(wel=[((l, r, nc - 1 - c), q) for (l, r, c), q in m[s]['wel']], rch=m[s]['rch'][:, ::-1].copy())
    return m2

def transpose(m):
    m2 = dict(m); t = lambda a: np.swapaxes(a, -1, -2).copy()
    m2.update(nrow=m['ncol'], ncol=m['nrow'], delr=m['delc'].copy(), delc=m['delr'].copy(), k=t(m['k']), k33=t(m['k33']), idomain=t(m['idomain']))
    m2['chd'] = [((l, c, r), h) for (l, r, c), h in m['chd']]
    for s in ('A', 'B'):
        m2[s] = dict(wel=[((l, c, r), q) for (l, r, c), q in m[s]['wel']], rch=m[s]['rch'].T.copy())
    return m2

def add(a, b): return dict(wel=a['wel'] + b['wel'], rch=a['rch'] + b['rch'])
def scale(a, c): return dict(wel=[(x, q * c) for x, q in a['wel']], rch=a['rch'] * c)
ZERO = lambda m: dict(wel=[], rch=np.zeros((m['nrow'], m['ncol'])))

def diff(a, b, ref):
    rng = np.nanmax(ref) - np.nanmin(ref)
    return float(np.nanmax(np.abs(a - b)) / max(rng, 1.0))

os.makedirs(WORK, exist_ok=True)
with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        m = model(seed); rec = dict(seed=seed, shape=[m['nlay'], m['nrow'], m['ncol']], viol=[], err=None)
        rng = np.random.default_rng(seed + 1)
        base = run(m, m['A'], tag='base')
        if 'err' in base:
            rec['err'] = base['err']; fo.write(json.dumps(rec) + '\n'); print(seed, 'ERR', base['err'][-120:], flush=True); continue
        H = base['h']; checks = {}
        mm = mirror(m); r = run(mm, mm['A'], tag='mirror'); checks['mirror'] = r.get('err') or diff(r['h'][..., ::-1], H, H)
        mt = transpose(m); r = run(mt, mt['A'], tag='transpose'); checks['transpose'] = r.get('err') or diff(np.swapaxes(r['h'], -1, -2), H, H)
        c = float(rng.choice([2.0, 0.5, 3.7])); r = run(m, scale(m['A'], c), chd_scale=c, tag='scale'); checks['scale'] = r.get('err') or diff(r['h'], c * H, c * H)
        hB = run(m, m['B'], tag='B'); h0 = run(m, ZERO(m), tag='zero'); hAB = run(m, add(m['A'], m['B']), tag='AB')
        checks['superpose'] = next((x['err'] for x in (hB, h0, hAB) if 'err' in x), None) or diff(hAB['h'], H + hB['h'] - h0['h'], H)
        if len(m['A']['wel']) > 1:
            r = run(m, m['A'], tag='order', wel_order=list(rng.permutation(len(m['A']['wel'])))); checks['wellorder'] = r.get('err') or diff(r['h'], H, H)
        r = run(m, m['A'], tag='split', split=True); checks['wellsplit'] = r.get('err') or diff(r['h'], H, H)
        r = run(m, m['A'], tag='bicg', solver='BICGSTAB'); checks['solver'] = r.get('err') or diff(r['h'], H, H)
        checks['budget_pct'] = base['disc']
        for k, v in checks.items():
            if isinstance(v, str): rec['viol'].append((k, 'error: ' + v[-200:]))
            elif k == 'budget_pct':
                if v is None or abs(v) > 1e-6: rec['viol'].append((k, v))
            elif v > TOL: rec['viol'].append((k, v))
        rec['checks'] = {k: (v if not isinstance(v, str) else 'err') for k, v in checks.items()}
        fo.write(json.dumps(rec, default=float) + '\n'); fo.flush()
        print(seed, rec['shape'], 'viol', [v[0] for v in rec['viol']], {k: (f'{v:.1e}' if isinstance(v, float) else v) for k, v in rec['checks'].items()}, flush=True)
