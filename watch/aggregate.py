"""Merge nightly results into docs/data/history.json and rebuild docs/index.html.

    python watch/aggregate.py RESULTS_DIR [RESULTS_DIR ...]

Each RESULTS_DIR may contain CODE.json files written by watch/nightly.py.
Writes new_findings.md (empty if nothing new) for the workflow's issue step.
"""
import glob, html, json, os, sys, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, 'docs')
HIST = os.path.join(DOCS, 'data', 'history.json')
CODES = ['lammps', 'gromacs', 'openmm', 'pyscf', 'modflow', 'swmm']
NAMES = {'lammps': 'LAMMPS', 'gromacs': 'GROMACS', 'openmm': 'OpenMM', 'pyscf': 'PySCF', 'modflow': 'MODFLOW 6 (USGS)', 'swmm': 'SWMM 5 (EPA)'}
REPO = 'https://github.com/Shakhtar-Sankur/symmetry-hunter'

# Bugs found by Symmetry Hunter and reported upstream (shown on the page).
FOUND = [
    ('GROMACS', 'coulombtype = Ewald ignores the box tilt: wrong energies and forces in triclinic boxes', 'https://gitlab.com/gromacs/gromacs/-/work_items/5872', 'gromacs#5872'),
    ('LAMMPS', 'atom one rounding step below a non-periodic wall is lost or rejected in a triclinic box', 'https://github.com/lammps/lammps/issues/5409', 'lammps#5409'),
    ('PySCF', 'FFTDF Gamma-point integrals crash ("buffer is too small") for an equivalent, more skewed description of the same crystal', 'https://github.com/pyscf/pyscf/issues/3756', 'pyscf#3756'),
    ('EPA SWMM 5', 'buffer overflow: realpath() writes into the 260-byte InpDir (any relative input path aborts a fortified Linux build)', 'https://github.com/USEPA/Stormwater-Management-Model/issues/253', 'swmm#253'),
    ('EPA SWMM 5', 'rounded unit constants: the same network gives up to 3.3% different flows in US and SI units', 'https://github.com/USEPA/Stormwater-Management-Model/issues/254', 'swmm#254'),
    ('EPA SWMM 5', 'kinematic-wave tolerance EPSIL = 0.001: input order changes flows by up to 0.67%', 'https://github.com/USEPA/Stormwater-Management-Model/issues/255', 'swmm#255'),
]

def load_history():
    if os.path.exists(HIST): return json.load(open(HIST))
    return {'runs': []}

def main(dirs):
    hist = load_history(); new_runs = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, '**', '*.json'), recursive=True):
            try: r = json.load(open(f))
            except Exception: continue
            if r.get('code') in CODES and 'systems' in r:
                hist['runs'] = [x for x in hist['runs'] if not (x['code'] == r['code'] and x['date'] == r['date'])]
                hist['runs'].append(r); new_runs.append(r)
    hist['runs'].sort(key=lambda x: (x['date'], x['code']))
    os.makedirs(os.path.dirname(HIST), exist_ok=True)
    json.dump(hist, open(HIST, 'w'), indent=1, default=str)

    # issue text for genuinely new findings
    lines = []
    for r in new_runs:
        for item in r.get('new', []):
            lines.append(f"- **{NAMES[r['code']]}** ({r['version']}), {item['kind']} seed {item['seed']}: `{json.dumps(item['detail'], default=str)[:300]}`")
    md = ''
    if lines:
        shown, size = [], 0
        for l in lines:                                  # GitHub issues hold at most 65,536 characters
            if len(shown) >= 100 or size + len(l) > 50000: break
            shown.append(l); size += len(l) + 1
        more = f"\n- ... and {len(lines) - len(shown)} more (full list in the run's `results-*` artifacts)" if len(shown) < len(lines) else ''
        md = (f"Nightly run {new_runs[0]['date']} found {len(lines)} result(s) that do not match a known report.\n\n"
              + '\n'.join(shown) + more + "\n\nInputs are in the run's `repro-*` artifacts. Each needs to be reduced and checked by hand "
              "against the latest release before anything is reported upstream.\n")
    open(os.path.join(ROOT, 'new_findings.md'), 'w').write(md)
    write_page(hist)

def spark(vals, w=120, h=26):
    if not vals: return ''
    m = max(vals) or 1; n = len(vals)
    pts = ' '.join(f'{(i / max(1, n - 1)) * (w - 4) + 2:.1f},{h - 2 - (v / m) * (h - 4):.1f}' for i, v in enumerate(vals))
    return f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}" aria-hidden="true"><polyline points="{pts}"/></svg>'

def write_page(hist):
    runs = hist['runs']; e = html.escape
    by = {c: [r for r in runs if r['code'] == c] for c in CODES}
    total = sum(r['systems'] for r in runs); nights = len({r['date'] for r in runs})
    last = max((r['date'] for r in runs), default='—')
    rows = []
    for c in CODES:
        rs = by[c]
        if not rs:
            rows.append(f'<tr><td><b>{NAMES[c]}</b></td><td colspan="6" class="muted">not run yet</td></tr>'); continue
        r = rs[-1]; alltime = sum(x['systems'] for x in rs)
        known = ', '.join(f'<a href="{e(r["known_links"].get(k, "#"))}">{e(k)}</a> ×{n}' for k, n in sorted(r['known'].items())) or '—'
        newn = len(r['new'])
        status = '<span class="pill bad">needs review</span>' if newn else '<span class="pill ok">no new problems</span>'
        rows.append(f'<tr><td><b>{NAMES[c]}</b><div class="muted small">{e(r["version"])}</div></td>'
                    f'<td>{e(r["date"])}</td><td class="num">{r["systems"]}</td><td class="num">{alltime:,}</td>'
                    f'<td>{known}</td><td>{status}{f" <b>{newn}</b>" if newn else ""}</td>'
                    f'<td>{spark([x["systems"] for x in rs[-30:]])}</td></tr>')
    found = ''.join(f'<li><b>{e(c)}</b>: {e(t)} (<a href="{e(u)}">{e(k)}</a>)</li>' for c, t, u, k in FOUND)
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Symmetry Hunter nightly</title>
<meta name="description" content="Nightly physics-consistency checks and signed certificates for LAMMPS, GROMACS, OpenMM, PySCF, USGS MODFLOW 6 and EPA SWMM 5.">
<style>
:root{{--bg:#fbfaf7;--fg:#1d1c1a;--muted:#6b675f;--line:#e4e0d8;--card:#ffffff;--ok:#1f7a4d;--okbg:#e3f3ea;--bad:#a1321f;--badbg:#f8e4df;--acc:#2f5d8a}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151514;--fg:#ecebe7;--muted:#a19d94;--line:#2e2d2a;--card:#1c1c1a;--ok:#6fd39f;--okbg:#17352a;--bad:#f09a86;--badbg:#3d1f19;--acc:#8db7e0}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:28px 16px 48px}}h1{{font-size:26px;margin:0 0 4px}}h2{{font-size:17px;margin:28px 0 10px}}
.muted{{color:var(--muted)}}.small{{font-size:12.5px}}a{{color:var(--acc)}}
.stats{{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}}.stat{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:150px}}
.stat b{{display:block;font-size:22px}}.wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}}
table{{border-collapse:collapse;width:100%;min-width:720px}}th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:12.5px;color:var(--muted);font-weight:600}}tr:last-child td{{border-bottom:0}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
.pill{{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12.5px}}.ok{{background:var(--okbg);color:var(--ok)}}.bad{{background:var(--badbg);color:var(--bad)}}
.spark polyline{{fill:none;stroke:var(--acc);stroke-width:1.6}}ul{{padding-left:20px}}li{{margin:4px 0}}
</style></head><body><main>
<h1>Symmetry Hunter nightly</h1>
<p class="muted">Every night, new random systems are run through LAMMPS, GROMACS, OpenMM and PySCF, and new random groundwater and drainage models through USGS MODFLOW 6 and EPA SWMM 5. Each is then transformed in ways that must not change the result: moving, mirroring or renumbering the system, other thread or rank counts, equivalent box shapes, unit systems, input order. Results are compared with each other and with exact references. <a href="{REPO}">Source and method</a>.</p>
<p><b><a href="certificates/">Signed physics certificates</a></b>: the latest result for every code as a certificate anyone can verify.</p>
<div class="stats"><div class="stat"><span class="muted small">Systems tested</span><b>{total:,}</b></div>
<div class="stat"><span class="muted small">Nights</span><b>{nights}</b></div>
<div class="stat"><span class="muted small">Last run (UTC)</span><b>{e(last)}</b></div>
<div class="stat"><span class="muted small">Bugs found and reported</span><b>{len(FOUND)}</b></div></div>
<h2>Latest night</h2>
<div class="wrap"><table><thead><tr><th>Code</th><th>Date</th><th class="num">Systems</th><th class="num">All time</th><th>Known issues seen</th><th>Status</th><th>Last 30 nights</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<p class="small muted">"Known issues seen" counts results that match a bug already reported upstream. "Needs review" means a result matched no known report; it is checked by hand before anything is reported.</p>
<h2>Bugs found and reported upstream</h2><ul>{found}</ul>
<p class="small muted">Generated {datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")} UTC. Data: <a href="data/history.json">history.json</a>.</p>
</main></body></html>
'''
    open(os.path.join(DOCS, 'index.html'), 'w').write(page)

if __name__ == '__main__':
    main(sys.argv[1:] or ['results'])
