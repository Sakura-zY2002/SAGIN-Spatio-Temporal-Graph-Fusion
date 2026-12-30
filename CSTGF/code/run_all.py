"""Run the CSTGF experiments offline using the inputs in data/ and fixtures/."""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent


def check_group(label, patterns, expected):
    """Check file names and contents in a stable order, excluding run outputs."""
    names = sorted(p.relative_to(root).as_posix()
                   for pattern in patterns for p in root.glob(pattern) if p.is_file())
    total = hashlib.sha256()
    for name in names:
        data = (root / name).read_bytes()
        # Git can change line endings in text files during checkout.
        if not name.endswith(('.gz', '.npz')):
            data = data.replace(b'\r\n', b'\n')
        if name == 'code/run_all.py':
            # Exclude the source checksum itself from the bytes it covers.
            data = data.replace(expected.encode('ascii'), b'', 1)
        total.update(name.encode('utf-8') + b'\0' + hashlib.sha256(data).digest())
    if total.hexdigest() != expected:
        raise SystemExit(f'Package check failed for {label}. Check for missing, extra or changed files.')


def check_package():
    check_group('GPS products', ('data/gps/*.gz', 'data/*.gz', 'data/gps/sources.json'),
                '49960153e86d115d58b202dd2235cc24107195945d28cfc8d29aba94b5af226e')
    check_group('clock, orbit and synthetic inputs',
                ('data/cirt.*', 'data/iridium.tle', 'fixtures/modes.npz'),
                '1b72ab66f283d36f9f19046cff9cfbf03f70e43e98fa1f97a1d3a36c3a80d78c')
    check_group('documentation and dependencies',
                ('README.md', 'QUICK_START.md', 'DATA.md', 'requirements.txt',
                 'requirements/*.txt'),
                'e5eb7aa96bd9e6778965a7876400cb126e1179a9f8a179013647c08aa53b4b73')
    check_group('source code',
                ('run_sagin.py', 'train_sagin.py', 'code/*.py'),
                '708692ebee5e5e36aeca43688f1d82c3fcf16b371ade90da3fda44cc0f7e35cf')
    print('Checksums verified')


def example():
    import paired_study as study

    # First smooth trajectory of the first fit in set 1.
    graph_seed = 200000
    case = 'smooth'
    observation_seed = graph_seed + 10000 * (study.cases.index(case) + 1)
    weights = study.train(0)
    scores = study.evaluate(study.topology(graph_seed), observation_seed, case, weights, True)
    print(f"Set 1, {case} motion, graph {graph_seed}, {study.T} updates")
    print(f"Graph RMS error     {1000 * scores['guardgraph']:.3f} mm")
    print(f"Temporal RMS error  {1000 * scores['guardtime']:.3f} mm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    for task in ('example', 'synthetic', 'clocks', 'full', 'check'):
        options.add_argument('--' + task, dest='task', action='store_const', const=task)
    task = parser.parse_args().task or 'full'
    if task == 'check':
        check_package()
        return

    os.environ.update(PYTHONDONTWRITEBYTECODE='1', MKL_NUM_THREADS='1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if task == 'example':
        example()
        return

    synthetic = ['paired_study', 'nonlinear', 'budget_study', 'comparisons']
    clocks = ['replay', 'calendar_study']
    transfer = ['transfer_fits', 'gps_panel', 'transfer', 'gps_replay']
    scripts = {'synthetic': synthetic, 'clocks': clocks, 'full': synthetic + clocks + transfer}
    output = root / 'results'
    output.mkdir(exist_ok=True)
    for name in scripts[task]:
        print('Running', name, flush=True)
        subprocess.run([sys.executable, '-B', '-u', str(here / (name + '.py'))],
                       cwd=root, check=True)
    print('Output directory:', output)


if __name__ == '__main__':
    main()
