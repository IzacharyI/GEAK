#!/usr/bin/env python3
"""Offline knowledge for mode=mega: verified code, addressed by the operator's signature.

An entry is one verified version of a multi-rank operator at one launch count (a rung of the fusion ladder):

    <root>/<gfx>/<op>/<signature slug>/<n>L/patch.diff     the deliverable diff against the case's stock tree
                                             /report.md      optional: what the version is (read only by a lane that ports it)
                                             /meta.json      {signature, model, launches, speedup, max_error, source, ...}

The signature is the operator, not the task's name: op (attn | moe) + shape (hidden, heads / experts, inter, top-k, dtype
flags, context) + split (tp<n> | ep<n>). A case states it in meta.json `case`, e.g.
`mega_moe_ep8:h=4096,inter=1536,E=128,topk=8,fp8_blockscale`. Two uses:

    exact    same op, shape and split, same gfx: the patch is a seed lane, applied and verified in the run;
    related  same op and gfx, another shape or split: listed to the lead, never applied (a lane may port it).

    mega_kb.py sig      --case DIR
    mega_kb.py resolve  --root R --case DIR --gfx G --out DIR [--related-only] [--top 3]
    mega_kb.py promote  --root R --case DIR --gfx G --patch P --launches N --speedup X [--report F] [--max-error E]
                        [--source TEXT]
Each prints one JSON line. stdlib only.
"""
import argparse
import json
import os
import re
import shutil
import sys


def parse_case(case, meta=None):
    """`mega_<op>[_ep|_tp<n>]:k=v,...,flag` (+ meta tp/ep) -> {op, shape, split}."""
    meta = meta or {}
    head, _, body = str(case or '').partition(':')
    m = re.match(r'(?:mega_)?(attn|moe)(?:_(ep|tp)(\d+))?$', head.strip())
    if not m:
        return None
    op = m.group(1)
    shape, split = {}, None
    for tok in [t.strip() for t in body.split(',') if t.strip()]:
        k, eq, v = tok.partition('=')
        if k in ('tp', 'ep'):
            split = f'{k}{v}'
        else:
            shape[k] = v if eq else True
    if m.group(2):
        split = f'{m.group(2)}{m.group(3)}'
    for k in ('tp', 'ep'):
        if not split and meta.get(k):
            split = f'{k}{meta[k]}'
    return {'op': op, 'shape': shape, 'split': split or ''}


def case_signature(case_dir):
    p = os.path.join(case_dir, 'meta.json')
    if not os.path.isfile(p):
        return None, {}
    meta = json.load(open(p))
    sig = parse_case(meta.get('case'), meta)
    return sig, meta


def slug(sig):
    shape = '_'.join(f'{k}{v}' if v is not True else k for k, v in sorted(sig['shape'].items()))
    return re.sub(r'[^A-Za-z0-9._-]', '_', f"{shape}__{sig['split']}")


def entries(root, gfx, op):
    base = os.path.join(root, gfx, op)
    if not os.path.isdir(base):
        return
    for s in sorted(os.listdir(base)):
        for rung in sorted(os.listdir(os.path.join(base, s))):
            d = os.path.join(base, s, rung)
            mp, pp = os.path.join(d, 'meta.json'), os.path.join(d, 'patch.diff')
            if os.path.isfile(mp) and os.path.isfile(pp) and os.path.getsize(pp):
                e = json.load(open(mp))
                e['dir'], e['patch'] = d, pp
                yield e


def closeness(a, b):
    """Higher is closer: same shape (other split) > same model family keys > same op."""
    if a['shape'] == b['shape']:
        return 3
    common = [k for k in a['shape'] if k in b['shape'] and a['shape'][k] == b['shape'][k]]
    return 1 + (len(common) >= max(1, len(a['shape']) // 2))


def cmd_sig(a):
    sig, meta = case_signature(a.case)
    return {'signature': sig, 'slug': slug(sig) if sig else '', 'model': meta.get('model', '')}


def cmd_resolve(a):
    sig, _ = case_signature(a.case)
    if not sig:
        return {'reason': 'no_signature', 'exact': [], 'related': []}
    exact, related = [], []
    for e in entries(a.root, a.gfx, sig['op']):
        if e.get('signature') == sig:
            exact.append(e)
        else:
            e['closeness'] = closeness(sig, e['signature'])
            related.append(e)
    exact.sort(key=lambda e: -float(e.get('speedup', 0)))
    # Related: per other case, its fastest version and its fewest-launch version; closest cases first.
    by_case = {}
    for e in related:
        by_case.setdefault(slug(e['signature']), []).append(e)
    picked = []
    for es in sorted(by_case.values(), key=lambda es: (-es[0]['closeness'], -max(float(x['speedup']) for x in es))):
        fast = max(es, key=lambda x: float(x['speedup']))
        few = min(es, key=lambda x: (int(x['launches']), -float(x['speedup'])))
        picked += [fast] + ([few] if few is not fast else [])
    picked = picked[:a.top]
    out_rel = []
    for i, e in enumerate(picked):
        d = os.path.join(a.out, 'related', f'r{i + 1}_{e["launches"]}L')
        os.makedirs(d, exist_ok=True)
        for f in ('patch.diff', 'report.md', 'meta.json'):
            if os.path.isfile(os.path.join(e['dir'], f)):
                shutil.copy(os.path.join(e['dir'], f), os.path.join(d, f))
        out_rel.append({'id': f'r{i + 1}', 'dir': d, 'model': e.get('model', ''), 'signature': e['signature'],
                        'launches': int(e['launches']), 'speedup': float(e['speedup'])})
    return {'reason': 'ok', 'signature': sig,
            'exact': [{'rung': int(e['launches']), 'speedup': float(e['speedup']), 'patch': e['patch'],
                       'model': e.get('model', ''), 'dir': e['dir']} for e in ([] if a.related_only else exact)],
            'related': out_rel}


def cmd_promote(a):
    sig, meta = case_signature(a.case)
    if not sig:
        return {'reason': 'no_signature', 'written': False}
    d = os.path.join(a.root, a.gfx, sig['op'], slug(sig), f'{a.launches}L')
    old = os.path.join(d, 'meta.json')
    if os.path.isfile(old) and float(json.load(open(old)).get('speedup', 0)) >= a.speedup:
        return {'reason': 'not_better', 'written': False, 'dir': d}
    os.makedirs(d, exist_ok=True)
    shutil.copy(a.patch, os.path.join(d, 'patch.diff'))
    if a.report and os.path.isfile(a.report):
        shutil.copy(a.report, os.path.join(d, 'report.md'))
    m = {'signature': sig, 'model': meta.get('model', ''), 'case': meta.get('case', ''), 'gfx': a.gfx,
         'launches': a.launches, 'speedup': a.speedup, 'max_error': a.max_error, 'source': a.source}
    json.dump(m, open(old, 'w'), indent=1, sort_keys=True)
    return {'reason': 'ok', 'written': True, 'dir': d}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sig')
    s.add_argument('--case', required=True)
    r = sub.add_parser('resolve')
    for k in ('--root', '--case', '--gfx', '--out'):
        r.add_argument(k, required=True)
    r.add_argument('--related-only', action='store_true')
    r.add_argument('--top', type=int, default=3)
    p = sub.add_parser('promote')
    for k in ('--root', '--case', '--gfx', '--patch'):
        p.add_argument(k, required=True)
    p.add_argument('--launches', type=int, required=True)
    p.add_argument('--speedup', type=float, required=True)
    p.add_argument('--report', default='')
    p.add_argument('--max-error', type=float, default=None)
    p.add_argument('--source', default='')
    a = ap.parse_args()
    res = {'sig': cmd_sig, 'resolve': cmd_resolve, 'promote': cmd_promote}[a.cmd](a)
    print(json.dumps(res, separators=(',', ':')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
