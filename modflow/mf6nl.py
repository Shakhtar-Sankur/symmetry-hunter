# Physics-rule certification for MODFLOW 6, nonlinear round: unconfined layers (Newton), rivers, drains.
# Nonlinear, so no scaling/superposition. Exact-answer checks:
#   mirror / transpose : geometry symmetries -> heads mirrored / transposed
#   rivorder           : river cells listed in a different order -> identical heads
#   drnsplit           : one drain split into two half-conductance drains in the same cell -> identical heads
#   pkgsplit           : river list split across two RIV packages -> identical heads
#   solver             : stronger preconditioner (ILUT level 7, RCM reordering) -> identical heads (to tolerance)
#   budget             : percent discrepancy ~ 0
import json, os, shutil, subprocess, sys
import numpy as np
import flopy
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
MF6 = os.environ.get('MF6', os.path.join(HERE, 'bin', 'mf6'))
OUT = sys.argv[1] if len(sys.argv) > 1 else 'mf6nl.jsonl'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NSYS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
WORK = os.path.join(os.getcwd(), 'mf6nlwork')
TOL = 1e-6

def model(seed):
    rng = np.random.default_rng(seed + 50_000)
    nlay, nrow, ncol = int(rng.integers(1, 4)), int(rng.integers(5, 22)), int(rng.integers(5, 22))
    delr = rng.uniform(10, 200, ncol); delc = rng.uniform(10, 200, nrow)
    top = 70.0; thick = np.r_[50.0, rng.uniform(5, 30, nlay - 1)]; botm = top - np.cumsum(thick)
    k = np.exp(rng.normal(np.log(10), 1.0, (nlay, nrow, ncol))); k33 = k * rng.uniform(0.05, 1.0)
    idomain = np.ones((nlay, nrow, ncol), int)
    chd = []
    for r in range(nrow):
        for c, h in ((0, rng.uniform(45, 60)), (ncol - 1, rng.uniform(30, 40))):
            chd.append(((0, r, c), float(h)))
    inner = [(r, c) for r in range(nrow) for c in range(1, ncol - 1)]
    pick = lambda n: [inner[i] for i in rng.choice(len(inner), min(n, len(inner)), replace=False)]
    riv = [((0, r, c), float(rng.uniform(35, 55)), float(rng.uniform(1, 500)), 0.0) for r, c in pick(int(rng.integers(2, 12)))]
    riv = [(cell, stage, cond, stage - rng.uniform(1, 5)) for cell, stage, cond, _ in riv]
    drn = [((0, r, c), float(rng.uniform(30, 50)), float(rng.uniform(1, 300))) for r, c in pick(int(rng.integers(1, 8)))]
    strong = rng.random() < 0.4                                   # heavy pumping: drives cells dry (water table below layer bottom)
    wel = [((0, r, c), float(rng.uniform(-6000, -2000) if strong else rng.uniform(-200, 100))) for r, c in pick(int(rng.integers(1, 5)))]
    rch = rng.uniform(0, 1e-3, (nrow, ncol)) * (rng.random() < 0.7)
    return dict(seed=seed, nlay=nlay, nrow=nrow, ncol=ncol, delr=delr, delc=delc, top=top, botm=botm, k=k, k33=k33,
                idomain=idomain, chd=chd, riv=riv, drn=drn, wel=wel, rch=rch)

def run(m, tag, solver='BICGSTAB', riv_order=None, drn_split=False, pkg_split=False):
    d = os.path.join(WORK, f"{m['seed']}_{tag}"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    sim = flopy.mf6.MFSimulation(sim_name='s', sim_ws=d, exe_name=MF6, verbosity_level=0)
    sim.simulation_data.float_precision = 17; sim.simulation_data.float_characters = 26   # write inputs at full double precision
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)])
    flopy.mf6.ModflowIms(sim, complexity='COMPLEX', outer_dvclose=1e-11, inner_dvclose=1e-12, rcloserecord=[1e-7, 'strict'],
                         outer_maximum=500, inner_maximum=3000, linear_acceleration='BICGSTAB', under_relaxation='DBD', **({'preconditioner_levels': 7, 'preconditioner_drop_tolerance': 1e-6, 'reordering_method': 'RCM'} if solver == 'ALT' else {}))
    g = flopy.mf6.ModflowGwf(sim, modelname='g', save_flows=True, newtonoptions='NEWTON UNDER_RELAXATION')
    flopy.mf6.ModflowGwfdis(g, nlay=m['nlay'], nrow=m['nrow'], ncol=m['ncol'], delr=m['delr'], delc=m['delc'],
                            top=m['top'], botm=m['botm'], idomain=m['idomain'])
    flopy.mf6.ModflowGwfic(g, strt=50.0)
    flopy.mf6.ModflowGwfnpf(g, icelltype=1, k=m['k'], k33=m['k33'])
    flopy.mf6.ModflowGwfchd(g, stress_period_data=[[c, h] for c, h in m['chd']])
    riv = list(m['riv'])
    if riv_order is not None: riv = [riv[i] for i in riv_order]
    rows = [[c, s, cd, b] for c, s, cd, b in riv]
    if pkg_split and len(rows) > 1:
        h = len(rows) // 2
        flopy.mf6.ModflowGwfriv(g, stress_period_data=rows[:h], pname='riv1', filename='g1.riv')
        flopy.mf6.ModflowGwfriv(g, stress_period_data=rows[h:], pname='riv2', filename='g2.riv')
    else: flopy.mf6.ModflowGwfriv(g, stress_period_data=rows)
    drn = list(m['drn'])
    if drn_split: drn = [(drn[0][0], drn[0][1], drn[0][2] / 2), (drn[0][0], drn[0][1], drn[0][2] / 2)] + drn[1:]
    flopy.mf6.ModflowGwfdrn(g, stress_period_data=[[c, e, cd] for c, e, cd in drn])
    flopy.mf6.ModflowGwfwel(g, stress_period_data=[[c, q] for c, q in m['wel']], auto_flow_reduce=float(os.environ['AFR']) if os.environ.get('AFR') else None)
    if np.any(m['rch']): flopy.mf6.ModflowGwfrcha(g, recharge=m['rch'])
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
    h = np.where(h < -1e29, np.nan, h)      # dry cells
    return dict(h=h, disc=disc)

def mirror(m):
    m2 = dict(m); f = lambda a: a[..., ::-1].copy(); nc = m['ncol']; mc = lambda cell: (cell[0], cell[1], nc - 1 - cell[2])
    m2.update(delr=m['delr'][::-1].copy(), k=f(m['k']), k33=f(m['k33']), idomain=f(m['idomain']), rch=m['rch'][:, ::-1].copy())
    m2['chd'] = [(mc(c), h) for c, h in m['chd']]; m2['riv'] = [(mc(x[0]),) + tuple(x[1:]) for x in m['riv']]
    m2['drn'] = [(mc(x[0]),) + tuple(x[1:]) for x in m['drn']]; m2['wel'] = [(mc(x[0]),) + tuple(x[1:]) for x in m['wel']]
    return m2

def transpose(m):
    m2 = dict(m); t = lambda a: np.swapaxes(a, -1, -2).copy(); tc = lambda cell: (cell[0], cell[2], cell[1])
    m2.update(nrow=m['ncol'], ncol=m['nrow'], delr=m['delc'].copy(), delc=m['delr'].copy(), k=t(m['k']), k33=t(m['k33']), idomain=t(m['idomain']), rch=m['rch'].T.copy())
    for key in ('chd', 'riv', 'drn', 'wel'): m2[key] = [(tc(x[0]),) + tuple(x[1:]) for x in m[key]]
    return m2

def diff(a, b, ref):
    if not np.array_equal(np.isnan(a), np.isnan(b)): return float('inf')       # dry-cell pattern differs
    rng = np.nanmax(ref) - np.nanmin(ref)
    return float(np.nanmax(np.abs(a - b)) / max(rng, 1.0))

os.makedirs(WORK, exist_ok=True)
with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        m = model(seed); rec = dict(seed=seed, shape=[m['nlay'], m['nrow'], m['ncol']], viol=[], err=None)
        rng = np.random.default_rng(seed + 1)
        base = run(m, 'base')
        if 'err' in base:
            rec['err'] = base['err']; fo.write(json.dumps(rec) + '\n'); print(seed, 'ERR', base['err'][-120:], flush=True); continue
        H = base['h']; checks = {}; rec['dry_cells'] = int(np.isnan(H).sum())
        mm = mirror(m); r = run(mm, 'mirror'); checks['mirror'] = r.get('err') or diff(r['h'][..., ::-1], H, H)
        mt = transpose(m); r = run(mt, 'transpose'); checks['transpose'] = r.get('err') or diff(np.swapaxes(r['h'], -1, -2), H, H)
        r = run(m, 'rivorder', riv_order=list(rng.permutation(len(m['riv'])))); checks['rivorder'] = r.get('err') or diff(r['h'], H, H)
        r = run(m, 'drnsplit', drn_split=True); checks['drnsplit'] = r.get('err') or diff(r['h'], H, H)
        r = run(m, 'pkgsplit', pkg_split=True); checks['pkgsplit'] = r.get('err') or diff(r['h'], H, H)
        r = run(m, 'alt', solver='ALT'); checks['solver'] = r.get('err') or diff(r['h'], H, H)
        checks['budget_pct'] = base['disc']
        for k, v in checks.items():
            if isinstance(v, str): rec['viol'].append((k, 'error: ' + v[-200:]))
            elif k == 'budget_pct':
                if v is None or abs(v) > 1e-4: rec['viol'].append((k, v))
            elif v > TOL: rec['viol'].append((k, v))
        rec['checks'] = {k: (v if not isinstance(v, str) else 'err') for k, v in checks.items()}
        fo.write(json.dumps(rec, default=float) + '\n'); fo.flush()
        print(seed, rec['shape'], 'dry', rec['dry_cells'], 'viol', [v[0] for v in rec['viol']], {k: (f'{v:.1e}' if isinstance(v, float) else v) for k, v in rec['checks'].items()}, flush=True)
