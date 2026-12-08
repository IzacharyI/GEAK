#!/usr/bin/env python3
"""Where a mode=mega run's time went: one ledger from the workflow transcripts and the GPU lock samples.

    python3 mega_ledger.py --wf <workflow transcript dir> [--samples gpu_samples.tsv] [--every 5] [--json out.json]

<workflow transcript dir> holds journal.jsonl and agent-*.jsonl / agent-*.meta.json (Claude Code writes them under
~/.claude/projects/<project>/<session>/subagents/workflows/<run id>/). The samples come from mega_gpu_sampler.py.

Per agent (by its label): wall time, model calls, peak context (input + cache read + cache write tokens of one call),
output tokens, Bash time, and Bash time in GPU commands (commands that go through gpu_lock.sh; a command an author runs in the
background is not timed here, so the samples, not this column, measure GPU queueing). Per role and per lane:
the same, summed. From the samples: the share of time the GPUs were held, the share with at least one request waiting,
and held/waiting time per requester (lane tree, verify or calibration dir), so contention between lanes is measured,
not guessed.

Isolation audit (--own-root): every tool call that names a result-bearing path outside this run is listed: the
arch note and packages under /sgl-workspace/mega/, docs/mega/RUNS.md and LEAN.md (results of earlier runs), and any
other run under mega_runs/. A hit is a lead to read, not a verdict: what was read decides whether the run is void.
"""
import argparse
import collections
import datetime
import glob
import json
import os
import re


def ts(s):
    return datetime.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def agent_stats(path):
    st = dict(calls=0, peak_ctx=0, out_tok=0, bash_s=0.0, gpu_s=0.0, gpu_cmds=0, t0=None, t1=None, ctx=[])
    pending = {}
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        t = d.get('timestamp')
        if t:
            t = ts(t)
            st['t0'] = t if st['t0'] is None else min(st['t0'], t)
            st['t1'] = t if st['t1'] is None else max(st['t1'], t)
        m = d.get('message') or {}
        if d.get('type') == 'assistant':
            u = m.get('usage') or {}
            ctx = u.get('input_tokens', 0) + u.get('cache_read_input_tokens', 0) + u.get('cache_creation_input_tokens', 0)
            if ctx:
                st['calls'] += 1
                st['ctx'].append(ctx)
                st['peak_ctx'] = max(st['peak_ctx'], ctx)
                st['out_tok'] += u.get('output_tokens', 0)
            for b in m.get('content') or []:
                if isinstance(b, dict) and b.get('type') == 'tool_use' and b.get('name') == 'Bash':
                    pending[b['id']] = (t, 'gpu_lock' in str((b.get('input') or {}).get('command', '')))
        elif d.get('type') == 'user' and isinstance(m.get('content'), list):
            for b in m['content']:
                if isinstance(b, dict) and b.get('type') == 'tool_result' and b.get('tool_use_id') in pending:
                    t0, gpu = pending.pop(b['tool_use_id'])
                    if t0 and t:
                        st['bash_s'] += t - t0
                        if gpu:
                            st['gpu_s'] += t - t0
                            st['gpu_cmds'] += 1
    return st


AUDIT = [r'/sgl-workspace/mega/', r'docs/mega/(RUNS|LEAN)\.md', r'MEGA_ARCH', r'mega_runs/(?!{own})[^/\s]+',
         r'expert_skills/skills/megamoe', r'expert_workflows/mega_fusion', r'mega_skill_src',
         r'cc_runs', r'/home/ccbare', r'/work/cc_',
         r'/sgl-workspace/GEAK\b', r'mega_vault', r'geak_runs', r'mega_tasks']   # bare-CC controls (D40); D45: the main checkout, the vault, old run trees, case sources


def audit(path, own):
    hits = []
    pats = [re.compile(p.format(own=re.escape(own))) for p in AUDIT]
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('type') != 'assistant':
            continue
        for b in (d.get('message') or {}).get('content') or []:
            if isinstance(b, dict) and b.get('type') == 'tool_use':
                txt = json.dumps(b.get('input') or {})
                for p in pats:
                    m = p.search(txt)
                    if m:
                        hits.append((d.get('timestamp', ''), b.get('name'), m.group(0), txt[:160]))
                        break
    return hits


def role_of(label):
    m = re.match(r'mega:(author|verify|plan|calibrate|final|reread|board|install|patch|fused|state|resume)', label)
    if m:
        return m.group(1)
    if label.startswith('clock '):
        return 'clock'
    return label.split(':')[0].split(' ')[0] or '?'


def lane_of(label):
    m = re.match(r'mega:(?:author|verify) r\d+ (\S+)', label)
    return m.group(1) if m else None


def requester(cwd):
    m = re.search(r'/round_\d+/([^/]+)/(verify|final)', cwd)
    if m:
        return 'verify ' + m.group(1)
    m = re.search(r'/lanes/([^/]+)', cwd) or re.search(r'/round_\d+/([^/]+)', cwd)
    if m:
        return 'lane ' + m.group(1)
    for k in ('verify', 'final', 'pc_calib', 'baseline', 'round_'):
        if k in cwd:
            return k
    return os.path.basename(cwd.rstrip('/')) or cwd


def samples(path, every):
    n = held = waiting = 0
    req = collections.defaultdict(lambda: [0.0, 0.0])   # requester -> [held s, waiting s]
    waiters = collections.Counter()
    t0 = t1 = None
    for line in open(path):
        p = line.rstrip('\n').split('\t')
        if len(p) < 6 or p[1] == '-1':
            continue
        t = float(p[0])
        t0 = t if t0 is None else t0
        t1 = t
        n += 1
        h, w = int(p[1]), int(p[2])
        held += h > 0
        waiting += w > 0
        waiters[w] += 1
        for c in filter(None, p[4].split(';')):
            req[requester(c)][0] += every
        for c in filter(None, p[5].split(';')):
            req[requester(c)][1] += every
    return dict(samples=n, span_h=((t1 - t0) / 3600 if n else 0), held_share=held / n if n else 0,
                wait_share=waiting / n if n else 0, waiters=dict(sorted(waiters.items())),
                by_requester={k: {'held_min': round(v[0] / 60, 1), 'wait_min': round(v[1] / 60, 1)} for k, v in sorted(req.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wf', required=True)
    ap.add_argument('--samples', default='')
    ap.add_argument('--every', type=float, default=5)
    ap.add_argument('--json', default='')
    ap.add_argument('--own-root', default='', help="this run's dir name under mega_runs/ (excluded from the audit)")
    a = ap.parse_args()
    agents = []
    for meta in sorted(glob.glob(os.path.join(a.wf, 'agent-*.meta.json'))):
        label = json.load(open(meta)).get('description', '?')
        st = agent_stats(meta.replace('.meta.json', '.jsonl'))
        if st['t0'] is None:
            continue
        st.pop('ctx')
        st['audit'] = audit(meta.replace('.meta.json', '.jsonl'), a.own_root or '\0')
        agents.append(dict(label=label, role=role_of(label), lane=lane_of(label), wall_min=round((st['t1'] - st['t0']) / 60, 1), **st))
    if not agents:
        raise SystemExit('no agent transcripts under ' + a.wf)
    t0 = min(x['t0'] for x in agents)
    t1 = max(x['t1'] for x in agents)

    def total(rows):
        return dict(n=len(rows), wall_min=round(sum(x['wall_min'] for x in rows), 1), calls=sum(x['calls'] for x in rows),
                    peak_ctx=max((x['peak_ctx'] for x in rows), default=0), out_tok=sum(x['out_tok'] for x in rows),
                    bash_min=round(sum(x['bash_s'] for x in rows) / 60, 1), gpu_min=round(sum(x['gpu_s'] for x in rows) / 60, 1),
                    gpu_cmds=sum(x['gpu_cmds'] for x in rows))
    by_role = {r: total([x for x in agents if x['role'] == r]) for r in sorted({x['role'] for x in agents})}
    by_lane = {l: total([x for x in agents if x['lane'] == l and x['role'] == 'author']) for l in sorted({x['lane'] for x in agents if x['lane']})}
    out = dict(span_h=round((t1 - t0) / 3600, 2), start=datetime.datetime.utcfromtimestamp(t0).strftime('%F %H:%M'),
               by_role=by_role, by_lane=by_lane,
               authors=[{k: x[k] for k in ('label', 'wall_min', 'calls', 'peak_ctx', 'out_tok', 'gpu_cmds')} | {'gpu_min': round(x['gpu_s'] / 60, 1),
                         'bash_min': round(x['bash_s'] / 60, 1)} for x in agents if x['role'] == 'author'])
    if a.samples and os.path.exists(a.samples):
        out['gpu'] = samples(a.samples, a.every)
    print(f"# mega ledger: {out['start']} UTC, {out['span_h']} h of agent activity\n")
    print('| role | agents | agent-min | model calls | peak ctx tok | out tok | bash min | GPU-cmd min | GPU cmds |\n|---|---|---|---|---|---|---|---|---|')
    for r, v in by_role.items():
        print(f"| {r} | {v['n']} | {v['wall_min']} | {v['calls']} | {v['peak_ctx']} | {v['out_tok']} | {v['bash_min']} | {v['gpu_min']} | {v['gpu_cmds']} |")
    print('\n| author turn | min | calls | peak ctx tok | GPU-cmd min (share of turn) | GPU cmds |\n|---|---|---|---|---|---|')
    for x in out['authors']:
        sh = x['gpu_min'] / x['wall_min'] if x['wall_min'] else 0
        print(f"| {x['label']} | {x['wall_min']} | {x['calls']} | {x['peak_ctx']} | {x['gpu_min']} ({sh:.0%}) | {x['gpu_cmds']} |")
    if 'gpu' in out:
        g = out['gpu']
        print(f"\nGPU locks over {g['span_h']:.2f} h ({g['samples']} samples): held {g['held_share']:.0%} of the time, "
              f">=1 request waiting {g['wait_share']:.0%}; waiters histogram {g['waiters']}\n")
        print('| requester | held min | waiting min |\n|---|---|---|')
        for k, v in g['by_requester'].items():
            print(f"| {k} | {v['held_min']} | {v['wait_min']} |")
    hits = [(x['label'],) + h for x in agents for h in x['audit']]
    out['audit'] = hits
    print(f"\nIsolation audit: {len(hits)} hit(s)" + ('' if hits else ' (clean)'))
    for h in hits[:40]:
        print(f"- {h[0]} {h[1][:19]} {h[2]}: `{h[3]}` in {h[4][:120]}")
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
