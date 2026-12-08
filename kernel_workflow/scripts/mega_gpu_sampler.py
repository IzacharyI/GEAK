#!/usr/bin/env python3
"""Sample who holds and who waits for the GEAK GPU locks, without touching the run.

    python3 mega_gpu_sampler.py --out samples.tsv [--every 5] [--lock-dir /tmp/team_gpu_locks] [--until-epoch N]
                                [--script-match <run's workflow tree>]

One TSV line per sample: epoch, holders, waiters, mean GPU use %, holder cwds, waiter cwds (';'-joined).
A holder is a gpu_lock.sh request whose process tree owns a flock on a per-GPU lock file (from /proc/locks);
a waiter is any other request (waiters hold only their request_<id>.lock, which is not counted).
The cwd tells which lane, verify or calibration asked. mega_ledger.py reads the file.
"""
import argparse
import json
import os
import re
import subprocess
import time


GPU_LOCK = re.compile(r'(gpu_\d+|.+\.gpu\d+)\.lock$')   # gpu_lease.py: gpu_N.lock, or <host_scope>.gpuN.lock


def lock_inodes(lock_dir):
    """Per-GPU lock files only. A waiting request also holds a flock, on its request_<id>.lock (gpu_lease.py's
    liveness proof), so counting every *.lock (before 2026-12-08) made each waiter look like a holder."""
    out = {}
    for f in os.listdir(lock_dir):
        if GPU_LOCK.match(f):
            out[os.stat(os.path.join(lock_dir, f)).st_ino] = f
    return out


def holder_pids(inodes):
    pids = set()
    with open('/proc/locks') as f:
        for line in f:
            p = line.split()
            if '->' in p or len(p) < 6 or p[1] != 'FLOCK':
                continue
            if int(p[5].split(':')[-1]) in inodes:
                pids.add(int(p[4]))
    return pids


def lock_procs(match=''):
    """Top-level gpu_lock.sh processes (a child whose parent is also gpu_lock.sh is the same request). With
    `match`, only requests whose gpu_lock.sh path contains it (one run's workflow tree), so concurrent runs and
    tests on other lock dirs are not counted."""
    procs = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            cmd = open(f'/proc/{d}/cmdline', 'rb').read().split(b'\0')
            if not any(c.endswith(b'gpu_lock.sh') and match.encode() in c for c in cmd):
                continue
            ppid = int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1])
            procs[int(d)] = (ppid, os.readlink(f'/proc/{d}/cwd'))
        except (OSError, ValueError, IndexError):
            continue
    return {p: v[1] for p, v in procs.items() if v[0] not in procs}


def ancestors(pid):
    out = []
    while pid > 1 and len(out) < 64:
        out.append(pid)
        try:
            pid = int(open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def gpu_use():
    try:
        j = json.loads(subprocess.run(['rocm-smi', '--showuse', '--json'], capture_output=True, text=True, timeout=20).stdout)
        v = [float(x.get('GPU use (%)', 0)) for x in j.values() if isinstance(x, dict)]
        return sum(v) / len(v) if v else -1
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=float, default=5)
    ap.add_argument('--lock-dir', default='/tmp/team_gpu_locks')
    ap.add_argument('--until-epoch', type=float, default=0)
    ap.add_argument('--script-match', default='', help="count only requests whose gpu_lock.sh path contains this (the run's tree)")
    a = ap.parse_args()
    while not a.until_epoch or time.time() < a.until_epoch:
        t = time.time()
        try:
            inodes = lock_inodes(a.lock_dir)
            held = holder_pids(inodes)
            procs = lock_procs(a.script_match)
            # The flock holder is a descendant of the top-level request (gpu_lock.sh -> subshell -> gpu_lease.py ...):
            # walk each holder's ancestry up to a top-level request. (Before 2026-12-08 only the direct parent was
            # checked, which counted a holder two levels down as waiting.)
            owners = {a for h0 in held for a in ancestors(h0) if a in procs}
            h = [c for p, c in procs.items() if p in owners]
            w = [c for p, c in procs.items() if p not in owners]
            line = f'{t:.0f}\t{len(h)}\t{len(w)}\t{gpu_use():.0f}\t{";".join(h)}\t{";".join(w)}\n'
        except Exception as e:   # a process that exits mid-sample
            line = f'{t:.0f}\t-1\t-1\t-1\terr {e}\t\n'
        with open(a.out, 'a') as f:
            f.write(line)
        time.sleep(max(0.5, a.every - (time.time() - t)))


if __name__ == '__main__':
    main()
