# Physics-rule certification for EPA SWMM 5 (storm-water / urban drainage model).
# Random tree drainage networks with subcatchments and a design storm; checks:
#   rename  : every element renamed -> results identical (names carry no physics)
#   reorder : entries of every section listed in a different order -> results identical (or report the difference)
#   units   : same network in US units (CFS, ft, in, ac) and SI units (CMS, m, mm, ha) -> same results after conversion
#   continuity : SWMM's own runoff and flow-routing continuity errors
import json, os, random, re, shutil, sys, tempfile
import numpy as np
from swmm.toolkit import solver, output, shared_enum as E

OUT = sys.argv[1] if len(sys.argv) > 1 else 'swmm.jsonl'
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
NSYS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
FT, IN, AC = 0.3048, 25.4, 0.40468564224        # m per ft, mm per in, ha per acre
CFS = 0.028316846592                             # m3/s per ft3/s

def network(seed):
    rng = random.Random(seed)
    n = rng.randint(4, 25)
    parent = {i: rng.randrange(0, i) if i else None for i in range(n)}     # node 0 drains to the outfall
    inv = {0: 10.0}
    for i in range(1, n): inv[i] = inv[parent[i]] + rng.uniform(0.2, 1.5)    # ft, rising upstream
    nodes = [dict(name=f'J{i}', invert=inv[i], maxdepth=rng.uniform(6, 15)) for i in range(n)]
    links = [dict(name=f'C{i}', frm=f'J{i}', to=(f'J{parent[i]}' if i else 'OUT'), length=rng.uniform(150, 900),
                  n=rng.uniform(0.011, 0.016), diam=rng.choice([1.0, 1.5, 2.0, 2.5, 3.0])) for i in range(n)]
    subs = [dict(name=f'S{j}', outlet=f'J{rng.randrange(n)}', area=rng.uniform(1, 25), imperv=rng.uniform(10, 90),
                 width=rng.uniform(100, 1500), slope=rng.uniform(0.2, 5)) for j in range(rng.randint(2, 12))]
    storm = [round(rng.uniform(0, 1.2) * np.sin(np.pi * k / 12) ** 2, 4) for k in range(13)]   # in/hr, 5-min steps
    return dict(seed=seed, nodes=nodes, links=links, subs=subs, storm=storm, outinv=8.0,
                routing=rng.choice(['KINWAVE', 'DYNWAVE']), step=rng.choice(['00:00:15', '00:00:30']))

def inp(net, units='US', order=None, names=None):
    """Write the model; units='SI' converts every input exactly; order: dict section->permutation; names: rename map."""
    nm = (lambda s: names.get(s, s)) if names else (lambda s: s)
    si = units == 'SI'
    L = (lambda ft: ft * FT) if si else (lambda ft: ft)
    A = (lambda ac: ac * AC) if si else (lambda ac: ac)
    R = (lambda i: i * IN) if si else (lambda i: i)
    perm = lambda key, seq: [seq[i] for i in order[key]] if order and key in order else seq
    o = ['[TITLE]', 'symhunt', '[OPTIONS]', f'FLOW_UNITS {"CMS" if si else "CFS"}', 'INFILTRATION HORTON', f'FLOW_ROUTING {net["routing"]}',
         'START_DATE 01/01/2026', 'START_TIME 00:00:00', 'END_DATE 01/01/2026', 'END_TIME 06:00:00', 'REPORT_STEP 00:05:00',
         'WET_STEP 00:01:00', 'DRY_STEP 00:05:00', f'ROUTING_STEP {net["step"]}', 'ALLOW_PONDING NO', 'SKIP_STEADY_STATE NO',
         '[RAINGAGES]', f'G1 INTENSITY 0:05 1.0 TIMESERIES TS1',
         '[SUBCATCHMENTS]'] + [f'{nm(s["name"])} G1 {nm(s["outlet"])} {A(s["area"]):.12g} {s["imperv"]:.12g} {L(s["width"]):.12g} {s["slope"]:.12g} 0' for s in perm('subs', net['subs'])] + \
        ['[SUBAREAS]'] + [f'{nm(s["name"])} 0.012 0.15 {R(0.05):.12g} {R(0.1):.12g} 25 OUTLET' for s in perm('subs', net['subs'])] + \
        ['[INFILTRATION]'] + [f'{nm(s["name"])} {R(3.0):.12g} {R(0.5):.12g} 4 7 0' for s in perm('subs', net['subs'])] + \
        ['[JUNCTIONS]'] + [f'{nm(j["name"])} {L(j["invert"]):.12g} {L(j["maxdepth"]):.12g} 0 0 0' for j in perm('nodes', net['nodes'])] + \
        ['[OUTFALLS]', f'{nm("OUT")} {L(net["outinv"]):.12g} FREE NO'] + \
        ['[CONDUITS]'] + [f'{nm(c["name"])} {nm(c["frm"])} {nm(c["to"])} {L(c["length"]):.12g} {c["n"]:.12g} 0 0 0 0' for c in perm('links', net['links'])] + \
        ['[XSECTIONS]'] + [f'{nm(c["name"])} CIRCULAR {L(c["diam"]):.12g} 0 0 0 1' for c in perm('links', net['links'])] + \
        ['[TIMESERIES]'] + [f'TS1 {k * 5 // 60}:{k * 5 % 60:02d} {R(v):.12g}' for k, v in enumerate(net['storm'])] + \
        ['[REPORT]', 'SUBCATCHMENTS ALL', 'NODES ALL', 'LINKS ALL']
    return '\n'.join(o) + '\n'

def run(text, tag):
    d = tempfile.mkdtemp(prefix=f'sw-{tag}-')
    p = os.path.join(d, 'm.inp'); open(p, 'w').write(text)
    try:
        solver.swmm_run(p, os.path.join(d, 'm.rpt'), os.path.join(d, 'm.out'))
    except Exception as e:
        rpt = open(os.path.join(d, 'm.rpt')).read() if os.path.exists(os.path.join(d, 'm.rpt')) else ''
        shutil.rmtree(d, ignore_errors=True); return dict(err=f'{e} {rpt[-300:]}')
    rpt = open(os.path.join(d, 'm.rpt')).read()
    h = output.init(); output.open(h, os.path.join(d, 'm.out'))
    nper = output.get_times(h, E.Time.NUM_PERIODS)
    nn = output.get_proj_size(h)[E.ElementType.NODE]; nl = output.get_proj_size(h)[E.ElementType.LINK]
    nodes = {output.get_elem_name(h, E.ElementType.NODE, i): np.array(output.get_node_series(h, i, E.NodeAttribute.TOTAL_INFLOW, 0, nper - 1)) for i in range(nn)}
    depth = {output.get_elem_name(h, E.ElementType.NODE, i): np.array(output.get_node_series(h, i, E.NodeAttribute.INVERT_DEPTH, 0, nper - 1)) for i in range(nn)}
    flow = {output.get_elem_name(h, E.ElementType.LINK, i): np.array(output.get_link_series(h, i, E.LinkAttribute.FLOW_RATE, 0, nper - 1)) for i in range(nl)}
    output.close(h); shutil.rmtree(d, ignore_errors=True)
    ce = re.findall(r'Continuity Error \(%\) \.+\s+(-?[\d.]+)', rpt)
    return dict(inflow=nodes, depth=depth, flow=flow, continuity=[float(x) for x in ce])

def cmp(a, b, back=lambda k: k, fq=1.0, fd=1.0):
    """max relative difference of link flows and node depths between run a and run b (b keyed by renamed names)."""
    worst = 0.0
    for kind, f in (('flow', fq), ('depth', fd)):
        scale = max(1e-9, max(np.abs(v).max() for v in a[kind].values()))
        for k, v in a[kind].items():
            w = b[kind][back(k)] * f
            worst = max(worst, float(np.abs(v - w).max() / scale))
    return worst

with open(OUT, 'a') as fo:
    for seed in range(SEED0, SEED0 + NSYS):
        net = network(seed); rng = random.Random(seed + 9)
        rec = dict(seed=seed, nodes=len(net['nodes']), subs=len(net['subs']), routing=net['routing'], step=net['step'], viol=[], err=None)
        base = run(inp(net), 'base')
        if 'err' in base:
            rec['err'] = base['err'][-300:]; fo.write(json.dumps(rec) + '\n'); print(seed, 'ERR', rec['err'][-150:], flush=True); continue
        res = {}
        names = {n: f'X{rng.randrange(10**9)}_{i}' for i, n in enumerate([j['name'] for j in net['nodes']] + [c['name'] for c in net['links']] + [s['name'] for s in net['subs']] + ['OUT'])}
        r = run(inp(net, names=names), 'rename'); res['rename'] = r.get('err') or cmp(base, r, back=lambda k: names[k])
        order = {k: rng.sample(range(len(net[k])), len(net[k])) for k in ('nodes', 'links', 'subs')}
        r = run(inp(net, order=order), 'reorder'); res['reorder'] = r.get('err') or cmp(base, r)
        r = run(inp(net, units='SI'), 'si'); res['units'] = r.get('err') or cmp(base, r, fq=1 / CFS, fd=1 / FT)
        res['continuity_max_abs_pct'] = max(abs(x) for x in base['continuity']) if base['continuity'] else None
        for k, v in res.items():
            if isinstance(v, str): rec['viol'].append((k, 'error: ' + v[-200:]))
            elif k == 'rename' and v != 0.0: rec['viol'].append((k, v))
            elif k == 'reorder' and v > 1e-6: rec['viol'].append((k, v))
            elif k == 'units' and v > 1e-4: rec['viol'].append((k, v))
        rec['checks'] = {k: (v if not isinstance(v, str) else 'err') for k, v in res.items()}
        fo.write(json.dumps(rec, default=float) + '\n'); fo.flush()
        print(seed, net['routing'], net['step'], 'n', len(net['nodes']), 'viol', [v[0] for v in rec['viol']], {k: (f'{v:.1e}' if isinstance(v, float) else v) for k, v in rec['checks'].items()}, flush=True)
