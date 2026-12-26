"""Physics certificates: one certificate per code from the latest nightly results.

    python watch/certify.py RESULTS_DIR [RESULTS_DIR ...]

For every CODE.json written by watch/nightly.py, writes
    docs/certificates/CODE.json   the certificate (canonical JSON, signed in CI with Sigstore)
    docs/certificates/CODE.svg    a badge
and rebuilds docs/certificates/index.html.

A certificate states, for one release of one code on one night: how many random models were
tested, which physics rules were applied, the largest deviation seen for each rule that reports
a number, which known upstream issues were seen (with links) and how many results matched none.
In GitHub Actions the workflow signs each certificate with Sigstore keyless signing, so anyone can
check that it was produced by this repository's public workflow and not edited since:

    cosign verify-blob CODE.json --bundle CODE.json.sigstore.json \\
      --certificate-identity-regexp 'https://github.com/Shakhtar-Sankur/symmetry-hunter/.github/workflows/nightly.yml@.*' \\
      --certificate-oidc-issuer https://token.actions.githubusercontent.com
"""
import glob, hashlib, html, json, os, sys, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'docs', 'certificates')
REPO = 'https://github.com/Shakhtar-Sankur/symmetry-hunter'
SCHEMA = 'physics-certificate/0.1'

NAMES = {'lammps': 'LAMMPS', 'gromacs': 'GROMACS', 'openmm': 'OpenMM', 'pyscf': 'PySCF',
         'modflow': 'MODFLOW 6 (USGS)', 'swmm': 'SWMM 5 (EPA)'}
FIELD = {'lammps': 'molecular dynamics', 'gromacs': 'molecular dynamics', 'openmm': 'molecular dynamics',
         'pyscf': 'quantum chemistry (periodic)', 'modflow': 'groundwater flow', 'swmm': 'urban drainage and storm water'}

# Rules each code is tested against. 'check' names the numeric key reported per model (if any) and its tolerance.
RULES = {
    'lammps': [('translation', 'moving every atom by the same vector leaves energy and forces unchanged', None, None),
               ('renumbering', 'renumbering the atoms leaves every per-atom result unchanged', None, None),
               ('equivalent box', 'an orthogonal box written as a triclinic box with zero tilt gives the same result', None, None),
               ('box moved', 'shifting the whole periodic box leaves the physics unchanged', None, None),
               ('ranks and threads', 'other MPI rank counts give the same result to rounding', None, None)],
    'gromacs': [('translation', 'moving every atom by the same vector leaves energies and forces unchanged', None, None),
                ('renumbering', 'renumbering atoms leaves energies and per-atom forces unchanged', None, None),
                ('equivalent box', 'equivalent triclinic descriptions of the same lattice give the same result', None, None),
                ('exact Ewald', 'electrostatic energies match an independent Ewald sum', None, None),
                ('free energy', 'free-energy end states match plain runs of each state', None, None)],
    'openmm': [('translation', 'moving every atom leaves energy and forces unchanged', None, None),
               ('platforms', 'Reference and CPU platforms agree to the CPU platform\'s precision', None, None),
               ('equivalent box', 'equivalent periodic box vectors give the same result', None, None)],
    'pyscf': [('equivalent cell', 'equivalent lattice vectors of the same crystal give the same integrals', None, None),
              ('translation', 'moving every atom leaves the integrals unchanged', None, None)],
    'modflow': [('mirror', 'mirrored model gives mirrored heads', 'mirror', 1e-7),
                ('transpose', 'rows and columns swapped gives transposed heads', 'transpose', 1e-7),
                ('scaling', 'every stress and fixed head times c gives heads times c (confined models)', 'scale', 1e-7),
                ('superposition', 'h(A+B) = h(A) + h(B) - h(0) (confined models)', 'superpose', 1e-7),
                ('well order', 'wells listed in another order give identical heads', 'wellorder', 1e-7),
                ('well split', 'a well split into two halves in one cell gives identical heads', 'wellsplit', 1e-7),
                ('river order', 'river cells listed in another order give identical heads (water-table models)', 'rivorder', 1e-6),
                ('drain split', 'a drain split into two half-conductance drains gives identical heads', 'drnsplit', 1e-6),
                ('package split', 'rivers split across two packages give identical heads', 'pkgsplit', 1e-6),
                ('solver', 'another linear solver or preconditioner gives the same heads to tolerance', 'solver', 1e-6),
                ('water budget', 'the program\'s own water budget closes (percent discrepancy)', 'budget_pct', 1e-4)],
    'swmm': [('renaming', 'renaming every node, link and subcatchment gives bit-identical results', 'rename', 0.0),
             ('input order', 'listing every section in another order gives the same flows', 'reorder', 1e-6),
             ('units', 'the same network in US and SI units gives the same flows after conversion', 'units', 1e-4),
             ('continuity', 'the program\'s own runoff and routing continuity error, percent (reported, not a pass/fail rule)', 'continuity_max_abs_pct', None)],
}

def canon(o): return json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()

def latest(dirs):
    best = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, '**', '*.json'), recursive=True):
            try: r = json.load(open(f))
            except Exception: continue
            if r.get('code') in RULES and 'systems' in r:
                if r['code'] not in best or r['date'] >= best[r['code']]['date']: best[r['code']] = r
    return best

def certificate(r):
    code = r['code']; rules = []
    stats = r.get('rules') or {}
    for name, text, key, tol in RULES[code]:
        row = dict(rule=name, statement=text)
        if key and key in stats:
            row.update(models=stats[key]['n'], largest_deviation=stats[key]['max_abs'], tolerance=tol)
            row['holds'] = None if tol is None else stats[key]['max_abs'] <= tol
        rules.append(row)
    known = {k: dict(results=n, report=r.get('known_links', {}).get(k)) for k, n in sorted(r.get('known', {}).items())}
    new = len(r.get('new', []))
    verdict = 'FINDINGS UNDER REVIEW' if new else ('PASS WITH KNOWN ISSUES' if known else 'PASS')
    if r['systems'] == 0 or r['errors'] * 2 > r['systems']:
        verdict = 'INCOMPLETE RUN'                       # most models could not be run: no verdict on the code itself
    run = os.environ.get('GITHUB_RUN_ID')
    return dict(schema=SCHEMA, code=code, name=NAMES[code], field=FIELD[code], release=r.get('version'), night=r['date'],
                issued_utc=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                models_tested=r['systems'], clean=r['clean'], did_not_run=r['errors'],
                parallel_cases_not_run=r.get('parallel_not_run', 0), seeds_from=r.get('seeds_from'),
                verdict=verdict, unmatched_results=new, known_issues_seen=known, rules=rules,
                method=f'{REPO}#readme', rerun=f'python watch/nightly.py {code} --date {r["date"]}',
                workflow_run=f'{REPO}/actions/runs/{run}' if run else None,
                source_commit=os.environ.get('GITHUB_SHA'),
                results_sha256=hashlib.sha256(canon(r)).hexdigest())

def badge(c):
    col = {'PASS': '#1f7a4d', 'PASS WITH KNOWN ISSUES': '#9a6b00', 'FINDINGS UNDER REVIEW': '#a1321f', 'INCOMPLETE RUN': '#5b6470'}[c['verdict']]
    left, right = c['name'].split(' (')[0], c['verdict'].lower().replace(' with known issues', ' · known issues')
    lw, rw = 10 + 7.6 * len(left), 12 + 6.9 * len(right)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{lw + rw:.0f}" height="20" role="img" aria-label="{html.escape(left)}: {html.escape(right)}">'
            f'<rect width="{lw:.0f}" height="20" fill="#3b3b3b"/><rect x="{lw:.0f}" width="{rw:.0f}" height="20" fill="{col}"/>'
            f'<g fill="#fff" font-family="Verdana,DejaVu Sans,sans-serif" font-size="11"><text x="6" y="14">{html.escape(left)}</text>'
            f'<text x="{lw + 5:.0f}" y="14">{html.escape(right)}</text></g></svg>')

def page(certs):
    e = html.escape; cards = []
    for c in certs:
        rows = []
        for x in c['rules']:
            dev = '' if 'largest_deviation' not in x else f'{x["largest_deviation"]:.1e}'
            tol = '' if x.get('tolerance') is None else (f'≤ {x["tolerance"]:.0e}' if x['tolerance'] else 'exactly 0')
            ok = {True: '<span class="ok">holds</span>', False: '<span class="bad">exceeded</span>', None: ''}[x.get('holds')]
            rows.append(f'<tr><td><b>{e(x["rule"])}</b><div class="muted small">{e(x["statement"])}</div></td><td class="num">{x.get("models", "")}</td><td class="num">{dev}</td><td class="num">{tol}</td><td>{ok}</td></tr>')
        known = ''.join(f'<li><a href="{e(v["report"] or "#")}">{e(k)}</a>: {v["results"]} result(s)</li>' for k, v in c['known_issues_seen'].items()) or '<li>none</li>'
        cls = {'PASS': 'ok', 'PASS WITH KNOWN ISSUES': 'warn', 'FINDINGS UNDER REVIEW': 'bad', 'INCOMPLETE RUN': 'warn'}[c['verdict']]
        cards.append(f'''<section class="card" id="{c["code"]}"><div class="hd"><div><h2>{e(c["name"])}</h2><div class="muted small">{e(c["field"])} · {e(c["release"] or "?")} · night of {e(c["night"])}</div></div>
<div class="verdict {cls}">{e(c["verdict"])}</div></div>
<p>{c["models_tested"]} random models tested, {c["clean"]} clean, {c["did_not_run"]} did not run, {c["unmatched_results"]} result(s) matching no known report.{f' Multi-process cases could not be launched for {c["parallel_cases_not_run"]} model(s) on this run.' if c.get("parallel_cases_not_run") else ''}</p>
<div class="wrap"><table><thead><tr><th>Rule</th><th class="num">Models</th><th class="num">Largest deviation</th><th class="num">Tolerance</th><th></th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="small"><b>Known upstream issues seen:</b></p><ul class="small">{known}</ul>
<p class="small"><a href="{c["code"]}.json">certificate (JSON)</a> · <a href="{c["code"]}.json.sigstore.json">Sigstore signature</a> · <img src="{c["code"]}.svg" alt="badge" style="vertical-align:middle"></p></section>''')
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Physics certificates</title>
<meta name="description" content="Signed, nightly physics-rule certificates for LAMMPS, GROMACS, OpenMM, PySCF, USGS MODFLOW 6 and EPA SWMM 5.">
<style>
:root{{--bg:#fbfaf7;--fg:#1d1c1a;--muted:#6b675f;--line:#e4e0d8;--card:#fff;--ok:#1f7a4d;--okbg:#e3f3ea;--warn:#8a5a00;--warnbg:#fbefd5;--bad:#a1321f;--badbg:#f8e4df;--acc:#2f5d8a}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#151514;--fg:#ecebe7;--muted:#a19d94;--line:#2e2d2a;--card:#1c1c1a;--ok:#6fd39f;--okbg:#17352a;--warn:#f0c46a;--warnbg:#3a2e12;--bad:#f09a86;--badbg:#3d1f19;--acc:#8db7e0}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
main{{max-width:1040px;margin:0 auto;padding:28px 16px 48px}}h1{{font-size:26px;margin:0 0 6px}}h2{{font-size:19px;margin:0}}a{{color:var(--acc)}}
.muted{{color:var(--muted)}}.small{{font-size:13px}}.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:16px 0}}
.hd{{display:flex;justify-content:space-between;gap:12px;align-items:flex-start;flex-wrap:wrap}}.verdict{{padding:4px 10px;border-radius:99px;font-weight:600;font-size:13px}}
.verdict.ok,.ok{{color:var(--ok)}}.verdict.ok{{background:var(--okbg)}}.verdict.warn{{background:var(--warnbg);color:var(--warn)}}.verdict.bad{{background:var(--badbg);color:var(--bad)}}.bad{{color:var(--bad)}}
.wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:8px}}table{{border-collapse:collapse;width:100%;min-width:640px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}}th{{font-size:12.5px;color:var(--muted)}}tr:last-child td{{border-bottom:0}}.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
pre{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;overflow-x:auto;font-size:12.5px}}
</style></head><body><main>
<h1>Physics certificates</h1>
<p class="muted">An independent check, every night, of software that scientists, engineers and governments rely on. Each code is run on new random models and tested against rules physics guarantees: mirroring, renumbering, unit systems, input order and more. The latest result for each code is published as a certificate, signed by this repository's public GitHub workflow with <a href="https://www.sigstore.dev/">Sigstore</a>, so anyone can check where it came from and that it was not edited.</p>
<p class="small"><a href="../">Nightly dashboard</a> · <a href="{REPO}">source and method</a></p>
{"".join(cards)}
<h2 style="margin-top:28px">Verify a certificate</h2>
<pre>cosign verify-blob swmm.json --bundle swmm.json.sigstore.json \\
  --certificate-identity-regexp 'https://github.com/Shakhtar-Sankur/symmetry-hunter/.github/workflows/nightly.yml@.*' \\
  --certificate-oidc-issuer https://token.actions.githubusercontent.com</pre>
<p class="small muted">A certificate records what was tested and what was seen on one night. "Pass" means no rule was broken beyond its tolerance on those models; it is not a guarantee about models that were not tested. "Known issues" link to reports already filed with the code's maintainers. Generated {datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M")} UTC.</p>
</main></body></html>
'''

def main(dirs):
    os.makedirs(OUT, exist_ok=True)
    best = latest(dirs); certs = []
    for code in RULES:
        p = os.path.join(OUT, f'{code}.json')
        if code in best:
            c = certificate(best[code])
            with open(p, 'w') as f: f.write(json.dumps(c, indent=1, sort_keys=True))
            with open(os.path.join(OUT, f'{code}.svg'), 'w') as f: f.write(badge(c))
            certs.append(c)
        elif os.path.exists(p):
            certs.append(json.load(open(p)))            # keep the last certificate if tonight's run failed
    with open(os.path.join(OUT, 'index.html'), 'w') as f: f.write(page(certs))
    print('certificates:', ', '.join(f'{c["code"]}={c["verdict"]}' for c in certs))

if __name__ == '__main__':
    main(sys.argv[1:] or ['results'])
