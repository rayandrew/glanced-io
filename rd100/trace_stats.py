"""Count and time every event in all trace files of one run. Read-only.

Usage on tuolumne: python3 trace_stats.py sfno-lg/versions/v1/<run> 12
"""

import json, sys, glob, os, re, subprocess
from multiprocessing import Pool

B = "/p/vast1/dftracer-user/traces/glanced-io/"
pat = re.compile(r'"name":"([^"]*)".*?"dur":(\d+)')
ret = re.compile(r'"ret":(-?\d+)')


def one(f):
    d = {}
    b = [0, 0, 0, 0]
    n = 0
    p = subprocess.Popen(
        ["zcat", f], stdout=subprocess.PIPE, universal_newlines=True, errors="replace"
    )
    for l in p.stdout:
        n += 1
        m = pat.search(l)
        if not m:
            continue
        k = m.group(1)
        r = d.setdefault(k, [0, 0])
        r[0] += 1
        r[1] += int(m.group(2))
        if k == "pread":
            v = int(ret.search(l).group(1))
            if v < 4096:
                b[0] += 1
                b[1] += max(v, 0)
            else:
                b[2] += 1
                b[3] += v
    return ("worker" if f.endswith("-app.pfw.gz") else "rank"), d, b, n, os.path.getsize(f)


run = sys.argv[1]
fs = glob.glob(B + run + "/trace*.pfw.gz")
o = {
    "run": run,
    "files": len(fs),
    "lines": 0,
    "gz_bytes": 0,
    "worker": {},
    "rank": {},
    "pread": [0, 0, 0, 0],
}
with Pool(int(sys.argv[2])) as P:
    for t, d, b, n, s in P.imap_unordered(one, fs, 8):
        o["lines"] += n
        o["gz_bytes"] += s
        o["pread"] = [x + y for x, y in zip(o["pread"], b)]
        for k, v in d.items():
            r = o[t].setdefault(k, [0, 0])
            r[0] += v[0]
            r[1] += v[1]
print(json.dumps(o))
