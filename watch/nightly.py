"""Nightly run of Symmetry Hunter for one code.

    python watch/nightly.py CODE [--date YYYY-MM-DD] [--scale S] [--out results]

CODE is lammps, gromacs, openmm, pyscf, modflow (USGS MODFLOW 6) or swmm (EPA SWMM 5). Seeds are derived from the date, so every night
tests new random systems and any night can be re-run exactly. Every finding is sorted into
'known' (already reported upstream), 'tolerance' (grid/precision effects the hunters accept)
or 'new'. New findings keep their full input directory for reproduction.
"""
import argparse, datetime, json, os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Known upstream reports. A finding matching one of these is counted, not raised.
KNOWN = {
    'gromacs#5872': 'https://gitlab.com/gromacs/gromacs/-/work_items/5872',
    'gromacs#5716': 'https://gitlab.com/gromacs/gromacs/-/issues/5716',
    'lammps#5409': 'https://github.com/lammps/lammps/issues/5409',
    'lammps#5374': 'https://github.com/lammps/lammps/issues/5374',
    'openmm#5612': 'https://github.com/openmm/openmm/issues/5612',
    'pyscf#3756': 'https://github.com/pyscf/pyscf/issues/3756',
    'swmm#253': 'https://github.com/USEPA/Stormwater-Management-Model/issues/253',
    'swmm#254': 'https://github.com/USEPA/Stormwater-Management-Model/issues/254',
    'swmm#255': 'https://github.com/USEPA/Stormwater-Management-Model/issues/255',
}

def which(*names):
    for n in names:
        p = shutil.which(n)
        if p: return p
    return None

def version(code, exe):
    try:
        if code == 'lammps':
            out = subprocess.run([exe, '-h'], capture_output=True, text=True, timeout=60).stdout
            return next((l.strip() for l in out.splitlines() if 'Large-scale Atomic' in l), out.splitlines()[0] if out else '?').replace('Large-scale Atomic/Molecular Massively Parallel Simulator - ', 'LAMMPS ')
        if code == 'gromacs':
            out = subprocess.run([exe, '-quiet', '--version'], capture_output=True, text=True, timeout=60).stdout
            v = re.search(r'GROMACS version:\s*(\S+)', out); p = re.search(r'Precision:\s*(\S+)', out)
            return f"GROMACS {v.group(1) if v else '?'} ({p.group(1) if p else '?'} precision)"
        if code == 'modflow':
            out = subprocess.run([exe, '-v'], capture_output=True, text=True, timeout=60).stdout
            v = re.search(r'(\d+\.\d+\.\d+)', out)
            return f"MODFLOW 6 {v.group(1) if v else '?'}"
        if code == 'swmm':
            out = subprocess.run([sys.executable, '-c', 'from swmm.toolkit import solver; print(solver.swmm_get_version())'], capture_output=True, text=True, timeout=120).stdout.strip()
            return f'SWMM {out[0]}.{out[1]}.{int(out[2:])}' if out.isdigit() and len(out) >= 4 else f'SWMM {out}'
        mod = {'openmm': 'openmm', 'pyscf': 'pyscf'}[code]
        out = subprocess.run([sys.executable, '-c', f'import {mod}; print({mod}.__version__)'], capture_output=True, text=True, timeout=120).stdout.strip()
        return f'{code.upper() if code == "pyscf" else "OpenMM"} {out}'.replace('PYSCF', 'PySCF')
    except Exception as e:
        return f'? ({e})'

def run(cmd, cwd, env, log, timeout):
    with open(log, 'a') as f:
        f.write('$ ' + ' '.join(cmd) + '\n'); f.flush()
        try:
            subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            f.write(f'TIMEOUT after {timeout} s\n')

def jsonl(path):
    if not os.path.exists(path): return []
    out = []
    for l in open(path):
        try: out.append(json.loads(l))
        except json.JSONDecodeError: pass
    return out

def near_face(pos, L, tol=1e-9):
    """True if a coordinate lies on or one rounding step from a box face (the class of lammps#5374/#5409)."""
    return any(abs(p) <= tol * max(1, l) or abs(p - l) <= tol * max(1, l) for p, l in zip(pos, L))

def classify_lammps(rec, kind):
    """Return list of (label, detail) for one LAMMPS record. label = 'new' or a KNOWN key."""
    out = []
    if kind == 'hunt':
        if rec.get('status') != 'ok': return [('error', rec.get('err') or rec.get('status'))]
        for f in rec.get('findings', []):
            msg = f.get('msg', '') or ''
            if f['kind'] == 'error-only-in-variant' and any(k in msg for k in ('package installed', 'Unrecognized', 'Unknown pair style', 'not compiled')):
                continue                                   # feature not in this build: not a finding
            if f['kind'] == 'error-only-in-variant' and ('Lost atoms' in msg or 'Did not assign all atoms' in msg) and 'tri' in f['variant']:
                out.append(('lammps#5409', f))
            elif f['kind'] == 'physics-violation' and 'pppm' in str(rec.get('style')) and f.get('rel_dE', 1) < 1e-5 and f.get('rel_dF', 1) < 1e-4:
                continue                                   # PPPM is a grid method (accuracy ~1e-6): rounding, not a finding
            elif f['kind'] == 'physics-violation' and f.get('worst_pos') is not None and rec.get('L') and near_face(f['worst_pos'], rec['L']):
                out.append(('lammps#5374', f))
            elif f['kind'] == 'physics-violation' and f['variant'] in ('move-box', 'translate-wrap') and not rec.get('tri'):
                out.append(('lammps#5374', f))       # pair counted twice/missed at a periodic face after moving the box
            else:
                out.append(('new', f))
    else:   # edge sweep: hunter already separates the triclinic wall case
        if rec.get('base', {}).get('err'): return [('error', rec['base']['err'])]
        out += [('lammps#5409', k) for k in rec.get('known', [])]
        out += [('lammps#5374', k) for k in rec.get('known5374', [])]      # proved pair by pair against the exact energy
        out += [('new', v) for v in rec.get('viol', []) if 'mpirun not available' not in str(v)]
    return out

def classify_gromacs(rec, kind, ver):
    if rec.get('base_err'): return [('error', rec['base_err'])]
    out = [('gromacs#5872', k) for k in rec.get('known', [])]
    for v in rec.get('viol', []):
        name = v[0] if isinstance(v, (list, tuple)) else v
        if kind == 'fep' and rec.get('coul') == 'ljpme':
            m = re.search(r'(\d{4})\.(\d+)', ver)
            fixed = m and (int(m.group(1)), int(m.group(2))) >= (2026, 5)
            out.append(('new' if fixed else 'gromacs#5716', v))
        elif kind == 'hunt' and rec.get('method') == 'ewald' and rec.get('tri') and name in ('translate', 'image-shift'):
            out.append(('gromacs#5872', v))
        else:
            out.append(('new', v))
    return out

def classify_openmm(rec):
    out = []
    # In triclinic periodic boxes the base energy comes from the Reference platform, which has the known neighbour-list
    # bug. If every flagged CPU result agrees with the others but not with the base, the base is the one that is wrong.
    cpu = [f for f in rec.get('findings', []) if f['kind'] == 'physics-violation' and 'cpu' in f['variant'] and 'E_var' in f]
    base_wrong = False
    if rec.get('tri') and rec.get('method') not in ('NoCutoff', 'CutoffNonPeriodic') and len(cpu) >= 2:
        ev = [f['E_var'] for f in cpu]
        base_wrong = (max(ev) - min(ev)) <= 1e-4 * (abs(ev[0]) + 1)
    for f in rec.get('findings', []):
        if base_wrong and f in cpu:
            out.append(('openmm#5612', f)); continue
        reference = 'cpu' not in f['variant']
        if f['kind'] == 'physics-violation' and rec.get('tri') and reference and rec.get('method') not in ('NoCutoff', 'CutoffNonPeriodic'):
            out.append(('openmm#5612', f))         # Reference-platform neighbour list in triclinic boxes
        elif f['kind'] == 'physics-violation' and not reference and f.get('rel_dE', 1) < 1e-3 and f.get('rel_dF', 1) < 1e-3:
            continue                               # CPU platform is single precision: rounding, not a finding
        else:
            out.append(('new', f))
    return out

def classify_modflow(rec):
    if rec.get('err'):
        return [('error', rec['err'][-200:])]     # e.g. a random model with no steady solution (cut-off cells, over-pumping)
    return [('new', v) for v in rec.get('viol', [])]

def classify_swmm(rec):
    if rec.get('err'): return [('error', rec['err'][-200:])]
    out = []
    for k, v in rec.get('viol', []):
        if isinstance(v, str): out.append(('error', v))
        elif k == 'reorder' and rec.get('routing') == 'KINWAVE': out.append(('swmm#255', (k, v)))   # loose kinematic-wave tolerance
        elif k == 'units': out.append(('swmm#254', (k, v)))                                          # rounded unit constants
        else: out.append(('new', (k, v)))
    return out

def rule_stats(records):
    """Largest value of every numeric check over all records that carry a 'checks' dict."""
    st = {}
    for kind, r in records:
        for k, v in (r.get('checks') or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                d = st.setdefault(k, dict(n=0, max_abs=0.0)); d['n'] += 1; d['max_abs'] = max(d['max_abs'], abs(float(v)))
    return st

def classify_pyscf(rec):
    if rec.get('err'): return [('error', rec['err'])]
    return [('new', v) for v in rec.get('viol', [])]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('code', choices=['lammps', 'gromacs', 'openmm', 'pyscf', 'modflow', 'swmm'])
    ap.add_argument('--date', default=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d'))
    ap.add_argument('--scale', type=float, default=1.0, help='multiply the default number of systems')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    day = datetime.date.fromisoformat(a.date)
    seed0 = (day - datetime.date(2026, 1, 1)).days * 1000 + 10_000_000      # new seeds every night
    os.makedirs(a.out, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f'sh-{a.code}-')
    log = os.path.abspath(os.path.join(a.out, f'{a.code}.log'))
    env = dict(os.environ)
    t0 = time.time(); n = lambda k: max(1, int(k * a.scale))
    records = []   # (kind, record)

    if a.code == 'lammps':
        exe = os.environ.get('LMP') or which('lmp', 'lmp_mpi', 'lmp_serial')
        env['LMP'] = exe
        if 'LMPPOT' not in env:
            for base in (os.environ.get('CONDA_PREFIX', ''), '/usr/share/lammps', '/usr'):
                for dp, _, fs in os.walk(base or '/nonexistent'):
                    if 'Cu_u3.eam' in fs: env['LMPPOT'] = dp; break
                if 'LMPPOT' in env: break
        ver = version('lammps', exe)
        run([sys.executable, os.path.join(ROOT, 'lammps', 'hunt.py'), str(seed0), str(seed0 + n(120)), os.path.join(work, 'hunt.jsonl')], work, env, log, 5400)
        run([sys.executable, os.path.join(ROOT, 'lammps', 'edgehunt.py'), os.path.join(work, 'edge.jsonl'), str(seed0 + 500), str(n(40))], work, env, log, 3600)
        records += [('hunt', r) for r in jsonl(os.path.join(work, 'hunt.jsonl'))] + [('edge', r) for r in jsonl(os.path.join(work, 'edge.jsonl'))]
        classify = lambda kind, r: classify_lammps(r, kind)
        workdirs = {'hunt': os.path.join(ROOT, 'lammps', 'runs'), 'edge': os.path.join(work, 'edgework')}
    elif a.code == 'gromacs':
        exe = os.environ.get('GMX') or which('gmx_d', 'gmx_mpi_d')
        env['GMX'] = exe; ver = version('gromacs', exe)
        run([sys.executable, os.path.join(ROOT, 'gromacs', 'gmxhunt.py'), os.path.join(work, 'hunt.jsonl'), str(seed0), str(n(60))], work, env, log, 5400)
        run([sys.executable, os.path.join(ROOT, 'gromacs', 'gmxfep.py'), os.path.join(work, 'fep.jsonl'), str(seed0 + 500), str(n(15))], work, env, log, 3600)
        records += [('hunt', r) for r in jsonl(os.path.join(work, 'hunt.jsonl'))] + [('fep', r) for r in jsonl(os.path.join(work, 'fep.jsonl'))]
        classify = lambda kind, r: classify_gromacs(r, kind, ver)
        workdirs = {'hunt': os.path.join(work, 'gmxwork'), 'fep': os.path.join(work, 'fepwork')}
    elif a.code == 'openmm':
        ver = version('openmm', None)
        run([sys.executable, os.path.join(ROOT, 'openmm', 'ommhunt.py'), str(seed0), str(seed0 + n(200)), os.path.join(work, 'hunt.jsonl')], work, env, log, 5400)
        records += [('hunt', r) for r in jsonl(os.path.join(work, 'hunt.jsonl'))]
        classify = lambda kind, r: classify_openmm(r)
        workdirs = {}
    elif a.code == 'modflow':
        exe = os.environ.get('MF6') or which('mf6')
        env['MF6'] = exe; ver = version('modflow', exe)
        run([sys.executable, os.path.join(ROOT, 'modflow', 'mf6hunt.py'), os.path.join(work, 'linear.jsonl'), str(seed0), str(n(100))], work, env, log, 3600)
        run([sys.executable, os.path.join(ROOT, 'modflow', 'mf6nl.py'), os.path.join(work, 'nonlinear.jsonl'), str(seed0), str(n(60))], work, env, log, 3600)
        records += [('linear', r) for r in jsonl(os.path.join(work, 'linear.jsonl'))] + [('nonlinear', r) for r in jsonl(os.path.join(work, 'nonlinear.jsonl'))]
        classify = lambda kind, r: classify_modflow(r)
        workdirs = {}
    elif a.code == 'swmm':
        ver = version('swmm', None)
        run([sys.executable, os.path.join(ROOT, 'swmm', 'swmmhunt.py'), os.path.join(work, 'swmm.jsonl'), str(seed0), str(n(40))], work, env, log, 3600)
        records += [('network', r) for r in jsonl(os.path.join(work, 'swmm.jsonl'))]
        classify = lambda kind, r: classify_swmm(r)
        workdirs = {}
    else:
        ver = version('pyscf', None)
        run([sys.executable, os.path.join(ROOT, 'pyscf', 'pbchunt.py'), os.path.join(work, 'ints.jsonl'), str(seed0), str(n(300))], work, env, log, 3600)
        # full SCF energies take minutes per crystal and need lots of memory: run them separately, not nightly
        records += [('ints', r) for r in jsonl(os.path.join(work, 'ints.jsonl'))] + [('scf', r) for r in jsonl(os.path.join(work, 'scf.jsonl'))]
        classify = lambda kind, r: classify_pyscf(r)
        workdirs = {}

    summary = dict(code=a.code, date=a.date, version=ver, seeds_from=seed0, systems=len(records), clean=0,
                   errors=0, parallel_not_run=0, known={}, new=[], minutes=None)
    for kind, r in records:
        labels = classify(kind, r)
        if r.get('mpi_not_run'):
            summary['parallel_not_run'] += 1       # some multi-process cases could not be launched on this machine
            if not labels: summary['errors'] += 1; continue   # not fully tested, so not counted as clean
        if not labels: summary['clean'] += 1; continue
        if all(l == 'error' for l, _ in labels): summary['errors'] += 1; continue
        for l, detail in labels:
            if l in KNOWN: summary['known'][l] = summary['known'].get(l, 0) + 1
            elif l == 'new':
                item = dict(kind=kind, seed=r.get('seed'), detail=detail,
                            system={k: v for k, v in r.items() if k not in ('findings', 'viol', 'known', 'known5374', 'skip', 'box', 'mpi_not_run')})
                summary['new'].append(item)
                src = os.path.join(workdirs.get(kind, ''), str(r.get('seed')))
                if workdirs.get(kind) and os.path.isdir(src):
                    shutil.copytree(src, os.path.join(a.out, 'repro', a.code, f'{kind}-{r.get("seed")}'), dirs_exist_ok=True)
    summary['minutes'] = round((time.time() - t0) / 60, 1)
    summary['known_links'] = {k: KNOWN[k] for k in summary['known']}
    summary['rules'] = rule_stats(records)
    json.dump(summary, open(os.path.join(a.out, f'{a.code}.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != 'new'} | {'new': len(summary['new'])}, default=str))
    shutil.rmtree(work, ignore_errors=True)

if __name__ == '__main__':
    main()
