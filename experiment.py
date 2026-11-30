"""Run from the project directory. Python 3, standard library only."""
import csv
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

profile = sys.argv[1] if len(sys.argv) > 1 else 'demo'
settings = {'demo': (256, [100], [1, 2], 1),
            'study': (1024, [100, 1000], [1, 2, 4, 8], 3),
            'paper': (1024, [100, 1000, 10000, 100000], [1, 2, 4, 8], 3)}
side, limits, sizes, repeats = settings[profile]
folder = Path('results') / (profile + '-' + str(time.time_ns()))
folder.mkdir(parents=True)
modes = ['seq', 'static', 'dynamic', 'guided', 'sendrecv', 'gather']
jobs = [(limit, mode, p, rep) for limit in limits for mode in modes
        for p in ([1] if mode == 'seq' else sizes) for rep in range(1, repeats+1)]
random.Random(103).shuffle(jobs)
samples = defaultdict(list)
checksums = {}
with (folder/'runs.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['side', 'limit', 'mode', 'p', 'repeat', 'seconds', 'checksum'])
    for index, (limit, mode, p, rep) in enumerate(jobs, 1):
        env = dict(os.environ, OMP_NUM_THREADS=str(p), OMP_DYNAMIC='FALSE')
        if mode == 'seq':
            command = ['./sequential', 'seq']
        elif mode in ('gather', 'sendrecv'):
            command = ['mpirun', '-np', str(p), './distributed', mode]
        else:
            env['OMP_SCHEDULE'] = mode
            command = ['./threaded', 'omp']
        output = subprocess.check_output(command+[str(side), str(limit)], env=env, text=True)
        fields = dict(word.split('=') for word in output.split())
        elapsed = float(fields['seconds'])
        if int(fields['p']) != p or checksums.setdefault(limit, fields['checksum']) != fields['checksum']:
            raise RuntimeError('Number of workers or pixel checksum mismatch: '+output)
        samples[limit, mode, p].append(elapsed)
        writer.writerow([side, limit, mode, p, rep, elapsed, fields['checksum']])
        stream.flush()
        print(f'{index}/{len(jobs)}  {mode}  p={p}  limit={limit}  {elapsed:.5f}s', flush=True)
with (folder/'summary.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['limit','mode','p','mean_seconds','speedup','efficiency_percent'])
    for (limit, mode, p), times in sorted(samples.items()):
        speedup = mean(samples[limit,'seq',1]) / mean(times)
        writer.writerow([limit,mode,p,mean(times),speedup,100*speedup/p])
print(folder.resolve())
