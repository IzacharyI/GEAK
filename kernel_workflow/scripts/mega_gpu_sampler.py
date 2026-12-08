#!/usr/bin/env python3
"""Sample who holds and who waits for the GEAK GPU locks, without touching the run.

    python3 mega_gpu_sampler.py --out samples.tsv [--every 5] [--lock-dir /tmp/team_gpu_locks] [--until-epoch N]

One TSV line per sample: epoch, holders, waiters, mean GPU use %, holder cwds, waiter cwds (';'-joined).
A holder is a gpu_lock.sh process that owns a flock on a lock file (from /proc/locks); a waiter is any
other gpu_lock.sh process (the pool path retries flock -n, so waiters never show as blocked in /proc/locks).
The cwd tells which lane, verify or calibration asked. mega_ledger.py reads the file.
"""
import argparse
import json
import os
import subprocess
import time


def lock_inodes(lock_dir):
    out = {}
    for f in os.listdir(lock_dir):
        if f.endswith('.lock') and f != 'allocator.lock':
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


def lock_procs():
    """Top-level gpu_lock.sh processes (a child whose parent is also gpu_lock.sh is the same request)."""
    procs = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            cmd = open(f'/proc/{d}/cmdline', 'rb').read().split(b'\0')
            if not any(c.endswith(b'gpu_lock.sh') for c in cmd):
                continue
            ppid = int(open(f'/proc/{d}/stat').read().rsplit(')', 1)[1].split()[1])
            procs[int(d)] = (ppid, os.readlink(f'/proc/{d}/cwd'))
        except (OSError, ValueError, IndexError):
            continue
    return {p: v[1] for p, v in procs.items() if v[0] not in procs}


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
    a = ap.parse_args()
    while not a.until_epoch or time.time() < a.until_epoch:
        t = time.time()
        try:
            inodes = lock_inodes(a.lock_dir)
            held = holder_pids(inodes)
            procs = lock_procs()
            # flock is held by an open file description: the holder may be a child of the top-level process.
            def holds(pid):
                return pid in held or any(open(f'/proc/{h}/stat').read().rsplit(')', 1)[1].split()[1] == str(pid)
                                          for h in held if os.path.exists(f'/proc/{h}/stat'))
            h = [c for p, c in procs.items() if holds(p)]
            w = [c for p, c in procs.items() if not holds(p)]
            line = f'{t:.0f}\t{len(h)}\t{len(w)}\t{gpu_use():.0f}\t{";".join(h)}\t{";".join(w)}\n'
        except Exception as e:   # a process that exits mid-sample
            line = f'{t:.0f}\t-1\t-1\t-1\terr {e}\t\n'
        with open(a.out, 'a') as f:
            f.write(line)
        time.sleep(max(0.5, a.every - (time.time() - t)))


if __name__ == '__main__':
    main()
