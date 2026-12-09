#!/usr/bin/env node
// mode=mega (docs/mega/LEAN.md): the gates decided in code, the calibration check, the lane plan (investment
// floor, slots, rewind), verify only above the best, the finalist install, and the role fragments.
'use strict';
const fs = require('fs');
const path = require('path');
const WF = path.join(__dirname, '..');
const src = fs.readFileSync(path.join(WF, 'kernel_lane.js'), 'utf8');
let failed = 0;
const ok = (c, m) => { console.log(`  ${c ? 'ok' : 'FAIL'}: ${m}`); if (!c) failed += 1; };

const start = src.indexOf('// mode=mega reads a role file');
const end = src.indexOf('\n};\n', src.indexOf('const MEGA_STRATEGY = {')) + 3;
const block = src.slice(start, end);

// A sandbox around the mega block: agents are scripted by label prefix.
function sandbox(opts = {}) {
  const calls = [];
  const replies = opts.replies || {};
  const agentT = async (prompt, o) => {
    calls.push({ label: o.label, prompt });
    const key = Object.keys(replies).find((k) => o.label.startsWith(k));
    const r = key ? replies[key] : null;
    return typeof r === 'function' ? r(prompt, o) : r;
  };
  const env = new Function('A', 'agentT', 'opts', `
    const MEGA = true, BUDGET = 12, WORKFLOW_DIR = '/wf', EVAL_DIR = '/e', CANONICAL = '/e/workspace';
    const COMMANDMENT = '/e/COMMANDMENT.md', TASK = 'task', BASELINE_PER_CASE = [], STATE_DIR = '', DEADLINE_EPOCH = opts.deadline || 0;
    const GPU_JOB = 'group:0,1', GPU_SINGLE = '0', GPU_LIST = opts.gpuList || ['0', '1'], GPU_RESOURCE = { gpusPerJob: opts.perJob || 2 };
    let cumulative = 1, finalWinner = null, noImprove = 0, bestPerCase = [];
    const history = { rounds: [] };
    const says = (v, w) => String(v == null ? '' : v).trim().toLowerCase().startsWith(w);
    const obj = (p, r) => ({ type: 'object', properties: p, required: r || [] });
    const cfg = (o) => JSON.stringify(o), expertSkillsBlock = () => '', multiGpuBlock = () => '';
    const log = (m) => opts.logs.push(m);
    const vclock = opts.vclock || [];   // the clock reads around a gate (mega-v*) come from their own list
    const secondsLeft = async (tag) => (/^mega-v/.test(tag) ? (vclock.length ? vclock.shift() : Infinity)
      : (opts.clock && opts.clock.length ? opts.clock.shift() : Infinity));
    const bench = opts.bench || null, analysis = opts.analysis || null;
    ${block}
    return { MEGA_STRATEGY, megaGate, megaCalibrated, roleAgent, lanes: () => megaLanes, ladder: () => megaLadder, setLadder: (x) => { megaLadder = x; },
      setBase: (b) => { megaBaseLaunches = b; }, state: () => ({ cumulative, finalWinner }),
      setVerifyMax: (...x) => { megaVerifyS.push(...x); }, reserve: () => megaReserve() };
  `);
  const logs = [];
  return { ...env(opts.args || { target_guards: 't64', regression_floor_by_guard: { t32: 0.98 } }, agentT,
    { logs, deadline: opts.deadline, clock: opts.clock, vclock: opts.vclock, bench: opts.bench, analysis: opts.analysis, gpuList: opts.gpuList, perJob: opts.perJob }), calls, logs };
}
const pairs = (c, base, cand, n = 4) => Array.from({ length: n }, () => ({ case: c, base_ms: base, cand_ms: cand }));
const good = () => ({ correctness: 'pass', graph_replay: 'pass',
  pairs: [...pairs('t64', 208, 180), ...pairs('t32', 170, 140)],
  null_pairs: [{ case: 't64', a_ms: 208, b_ms: 207 }], launches: [{ case: 't64', base: 8, cand: 3 }] });

(async () => {
  console.log('# acceptance gate');
  const s = sandbox();
  const g = s.megaGate(good(), 4);
  ok(g.pass && Math.abs(g.score - 208 / 180) < 1e-9, 'a correct, faster, fewer-launch head passes with the target score');
  ok(!s.megaGate({ ...good(), correctness: 'fail' }, 4).pass, 'failed correctness fails');
  ok(!s.megaGate({ ...good(), graph_replay: 'fail' }, 4).pass, 'a failed graph replay fails');
  ok(/task rule/.test(s.megaGate({ ...good(), constraints: 'fail: int8 combine where the task forbids a lower-precision combine' }, 4).why),
    'a broken task rule fails even when the UT passes (MoE v2.4 int8 combine)');
  ok(!s.megaGate(good(), 8).pass, 'fewer target pairs than required fails');
  ok(!s.megaGate({ ...good(), null_pairs: [] }, 4).pass, 'a verify without null pairs fails');
  const noisy = good(); noisy.null_pairs = [{ case: 't64', a_ms: 208, b_ms: 160 }];
  ok(!s.megaGate(noisy, 4).pass, 'a gain inside the null spread fails');
  const oneLoss = good(); oneLoss.pairs[1] = { case: 't64', base_ms: 208, cand_ms: 210 };
  ok(!s.megaGate(oneLoss, 4).pass, 'one losing target pair fails');
  const regress = good(); regress.pairs = [...pairs('t64', 208, 180), ...pairs('t32', 170, 180)];
  ok(/floor/.test(s.megaGate(regress, 4).why), 'a regression case below its floor fails');
  const more = good(); more.launches = [{ case: 't64', base: 8, cand: 9 }];
  ok(/launches/.test(s.megaGate(more, 4).why), 'more launches than the baseline fails');
  s.setBase({ t64: 2 });
  ok(/launches/.test(s.megaGate(good(), 4).why), 'the benchmark baseline launch count is the reference');

  const odd = (n) => ({ case: 't64', a_ms: 208, b_ms: 208 * (1 + n) });
  const r4 = { ...good(), pairs: [...[1.408, 1.447, 0.642, 1.376, 1.401, 1.388, 1.387].map((r) => ({ case: 't64', base_ms: 208, cand_ms: 208 / r })),
    ...pairs('t32', 170, 140)], null_pairs: [0.002, 0.015, 0.003, 0.030, 0.012, 0.004].map(odd) };
  const s2 = sandbox();
  ok(s2.megaGate(r4, 4).pass, 'one odd slow pair among seven wins passes (MoE r4, 2026-12-01)');
  const fin = { ...r4, null_pairs: [0.539, 0.083, 0.007, 0.019, 0.008, 0.004].map(odd) };
  ok(s2.megaGate(fin, 4).pass, 'one wild null pair does not set the noise (MoE final, 2026-12-01)');
  const two = { ...r4, pairs: [...[1.4, 0.6, 0.7, 1.4, 1.4, 1.4, 1.4].map((r) => ({ case: 't64', base_ms: 208, cand_ms: 208 / r })), ...pairs('t32', 170, 140)] };
  ok(!s2.megaGate(two, 4).pass, 'two losing pairs of seven fail');

  console.log('# calibration');
  const pc = { control_pairs_pct: [-6, -7, -5.5, -6.2, -7.1], null_pairs_pct: [0.2, -0.5, 0.8, -0.3, 0.1, 0.4, -0.2, 0.6] };
  ok(s.megaCalibrated(pc), 'a control inside its band, clear of the null spread, passes');
  ok(!s.megaCalibrated({ ...pc, control_pairs_pct: [-2, -3, -5.5, -2.2, -1] }), 'a control median outside the band fails');
  ok(!s.megaCalibrated({ ...pc, null_pairs_pct: [7, -3, 3, -2.5, 2.5, 0, 0, 0] }), 'a control median under 3x the median null deviation fails');
  ok(s.megaCalibrated({ control_pairs_pct: [-4.56, -8.89, -5.64, -5.71, -6.75], null_pairs_pct: [8.18, -0.76, -1.36, -3.12, -0.7, 0.88, -4.65, -0.5] }),
    'one warm-up null outlier does not fail a clean control (MoE v2.5, 2026-12-02)');
  ok(s.megaCalibrated({ control_pairs_pct: [-8.27, -8.35, -5.84, -1.03, -7.36], null_pairs_pct: [2.73, 2.21, -3.47, 2.69, 1.68, -4.29, 0.43, 1.01] }),
    'the noisier MoE calibration (2026-12-01) passes');
  ok(s.megaCalibrated({ control_pairs_pct: [-5.88, -7.75, -6.02, -6.96, -7.10], null_pairs_pct: [-0.17, -0.68, 0.89, -0.22, -0.33, -1.26, -0.53, -0.70] }),
    'the calibration measured on the MoE case (2026-11-30) passes');
  ok(!s.megaCalibrated({ control_pairs_pct: [-6, -6, -6], null_pairs_pct: [0, 0, 0, 0] }), 'fewer than 4 control or null pairs fail');
  ok(s.megaCalibrated({ control_pairs_pct: [-6, -5.5, -7, -6.2], null_pairs_pct: [0.4, -0.5, 0.8, -0.3] }), 'four of each, one lease, is enough');
  ok(!s.megaCalibrated(undefined), 'no control fails');

  console.log('# final reserve follows the case (D46)');
  const rv0 = sandbox({ deadline: 1, clock: [3000] });
  ok(rv0.reserve() === 2700 && (await rv0.MEGA_STRATEGY.beforeRound(1)).stop, 'before any gate the reserve is 45 min, and a round needs 30 min on top');
  const rv1 = sandbox({ deadline: 1, clock: [3000] }); rv1.setVerifyMax(540);
  ok(rv1.reserve() === 1080 && !(await rv1.MEGA_STRATEGY.beforeRound(1)).stop, 'after 9-min gates (attn TP2) the reserve is 18 min and a 50-min tail is another round');
  const rv4 = sandbox({ deadline: 1 }); rv4.setVerifyMax(897, 1314, 845, 543);
  ok(Math.abs(rv4.reserve() - 1742) < 1, 'the median gate sets it, not one gate that waited for the lease (moe-v14: 29 min, not 44; D51)');
  const rv2 = sandbox({ deadline: 1 }); rv2.setVerifyMax(60);
  ok(rv2.reserve() === 900, 'never under 15 min');
  const rv3 = sandbox({ deadline: 1, args: { target_guards: 't64', mega_final_reserve_s: 2000 } }); rv3.setVerifyMax(540);
  ok(rv3.reserve() === 2000, 'a configured reserve is kept');

  ok(!/\bDate\.now\(|new Date\(/.test(block.replace(/\/\/.*$/gm, '')), 'the mega block reads no Date: a workflow has none, and every gate threw (moe-v13, D48)');
  const tv = sandbox({ deadline: 1, clock: [99999, 20000, 13000], vclock: [19000, 18460], args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': { positive_control: pc }, 'mega:verify': good(), 'mega:author': { lane_id: 'a', tree: '/t', head: 'h2', correctness: 'pass', author_score: 1.2 } } });
  await tv.MEGA_STRATEGY.beforeRound(1);
  await tv.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/t', head: 'h0', attempts: 0 }, goal: 'g' });
  ok(tv.calls.some((c) => c.label.startsWith('mega:verify')) && tv.reserve() === 1080, 'a gate is timed by the run clock: 9 min -> 18-min reserve');
  const th = sandbox({ deadline: 1, clock: [99999, 20000, 13000], args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': { positive_control: pc }, 'mega:verify': () => { throw new Error('boom'); },
      'mega:author': { lane_id: 'a', tree: '/t', head: 'h2', correctness: 'pass', author_score: 1.2 } } });
  await th.MEGA_STRATEGY.beforeRound(1);
  await th.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/t', head: 'h0', attempts: 0 }, goal: 'g' });
  ok(th.logs.some((m) => /a check failed: boom/.test(m)), 'a gate that throws is logged, not lost');

  console.log('# plan: slots, new lanes, investment floor, rewind');
  const k2 = sandbox({ replies: { 'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }, { lane_id: 'b', goal: 'g' }, { lane_id: 'c', goal: 'g' }] },
    'mega:author': { lane_id: 'x', tree: '/t', head: 'h1', correctness: 'pass', author_score: 1.3 } } });
  const d2 = (await k2.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions;
  ok(d2.length === 2 && d2.every((d) => d.lane.scope === undefined), 'full lanes (one measurement slot: 2 lanes by default); the framework does not split the task');
  await k2.MEGA_STRATEGY.author(1, d2[1]);
  const pp = k2.calls[k2.calls.length - 1].prompt;
  ok(/"GPU_ID":"group:0,1"/.test(pp) && !/SCOPE|WHOLE_GPU_ID/.test(pp), 'every lane works on the whole operator with the whole GPU group');
  ok(/"PEERS":\[\{"lane_id":"a"/.test(pp), 'an author sees its peers');
  const fr = sandbox({ replies: { 'mega:plan r1': { lanes: [{ lane_id: 'down', from_rung: 1, goal: 'g' }] } } });
  fr.lanes().push({ id: 'a', tree: '/e/lanes/a', head: 'h9', attempts: 9 }); fr.setLadder({ 1: { lane: 'a', head: 'one', score: 0.97, beats: false } });
  const nd = (await fr.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions.find((d) => d.lane.id === 'down');
  ok(nd && nd.lane.parent_tree === '/e/lanes/a' && nd.lane.parent_head === 'one', 'a lane can start from a rung\'s stone');
  const p = sandbox({ args: { target_guards: 't64', mega_lane_min_attempts: 3, mega_directions: 2, mega_r1_directions: 2 }, replies: {
    'mega:plan r1': { lanes: [{ lane_id: 'fuse', goal: 'one kernel' }, { lane_id: 'core', goal: 'gemm' },
      { lane_id: 'third', goal: 'x' }, { lane_id: 'Bad Id', goal: 'x' }] },
    'mega:plan r2': { lanes: [{ lane_id: 'core', goal: 'go', rewind_to: 'abc1234' }], close: ['fuse'] },
  } });
  const r1 = await p.MEGA_STRATEGY.plan(1, 12, { left: Infinity });
  ok(r1.directions.length === 2 && r1.directions.map((d) => d.lane.id).join() === 'fuse,core',
    'round 1 opens at most MEGA_K (2) lanes and ignores invalid ids');
  p.lanes().forEach((l) => { l.attempts = 1; });
  const r2 = await p.MEGA_STRATEGY.plan(2, 11, { left: Infinity });
  ok(p.lanes().find((l) => l.id === 'fuse').closed !== true, 'closing a lane under its floor is refused');
  ok(r2.directions.map((d) => d.lane.id).join() === 'core,fuse', 'an under-floor lane the plan skipped keeps its slot');
  ok(p.lanes().find((l) => l.id === 'core').rewind_to === 'abc1234', 'rewind_to reaches the lane');
  const wide = sandbox({ args: { target_guards: 't64', mega_lane_min_attempts: 1, mega_r1_directions: 4, mega_directions: 3 }, replies: {
    'mega:plan r1': { lanes: ['mk1', 'p2pov', 'stock', 'xgemm', 'fifth'].map((x) => ({ lane_id: x, goal: x })) },
    'mega:plan r2': { lanes: [{ lane_id: 'mk1', goal: 'g' }, { lane_id: 'p2pov', goal: 'g' }] } } });
  const w1 = (await wide.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions;
  ok(w1.length === 4 && w1.every((d) => d.turn_s === 5400) && /"SLOTS":4/.test(wide.calls[0].prompt) && /"TURN_S":5400/.test(wide.calls[0].prompt),
    'round 1 is wide and short: 4 lanes x 1.5 h when asked (v9)');
  wide.lanes().forEach((l) => { l.attempts = 1; });
  const w2 = (await wide.MEGA_STRATEGY.plan(2, 11, { left: Infinity })).directions;
  ok(w2.map((d) => d.lane.id).join() === 'mk1,p2pov' && w2.every((d) => d.turn_s === 10800) && !wide.lanes().some((l) => l.closed),
    'from round 2 the lead keeps 2 lanes x 3 h; the others wait, not closed (MoE v9 r2)');
  const rs = sandbox({ replies: { 'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }, { lane_id: 'b', goal: 'g' }, { lane_id: 'c', goal: 'g' }] } } });
  rs.lanes().push({ id: 'a', attempts: 9 }, { id: 'b', attempts: 9 }, { id: 'c', attempts: 9 });
  rs.lanes().push({ id: 'd', attempts: 9 }); rs.calls.length = 0;
  ok((await rs.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions.length === 2 && /"SLOTS":2/.test(rs.calls[0].prompt),
    'a resumed run does not widen round 1 again; later rounds hold the default width');
  const plan5 = { 'mega:plan r1': { lanes: ['a', 'b', 'c', 'd', 'e'].map((x) => ({ lane_id: x, goal: x })) } };
  const width = async (o) => { const t = sandbox({ ...o, replies: plan5 }); return (await t.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions.length; };
  const G8 = ['0', '1', '2', '3', '4', '5', '6', '7'];
  ok(await width({ gpuList: G8, perJob: 8 }) === 2 && await width({ gpuList: G8, perJob: 4 }) === 3 && await width({ gpuList: G8, perJob: 2 }) === 4
    && await width({ gpuList: G8, perJob: 1 }) === 4, 'width follows measurement slots + 1, at most 4: EP8 2, EP4 3, TP2 4 (D43)');
  ok(await width({ gpuList: G8, perJob: 8, args: { mega_r1_directions: 3 } }) === 3, 'an explicit width still wins');
  const fls = sandbox({ args: { mega_lane_min_attempts: 1 }, gpuList: G8, perJob: 8, replies: {
    'mega:plan r1': { lanes: [{ lane_id: 'fl', goal: 'floor', floor: true }, { lane_id: 'x', goal: 'x', floor: true }] },
    'mega:plan r2': { lanes: [{ lane_id: 'x', goal: 'g' }, { lane_id: 'y', goal: 'new' }] } } });
  await fls.MEGA_STRATEGY.plan(1, 12, { left: Infinity });
  ok(fls.lanes().filter((l) => l.floor).map((l) => l.id).join() === 'fl', 'one floor lane per run');
  fls.lanes().forEach((l) => { l.attempts = 1; }); fls.lanes().find((l) => l.id === 'x').score = 1.05;
  const f2 = (await fls.MEGA_STRATEGY.plan(2, 11, { left: Infinity })).directions.map((d) => d.lane.id);
  ok(f2.join() === 'fl,x', 'a floor lane without a passing gate keeps its slot although the lead left it out (moe-v11, D43)');
  fls.lanes().find((l) => l.id === 'fl').score = 1.08;
  ok((await fls.MEGA_STRATEGY.plan(2, 11, { left: Infinity })).directions.every((d) => d.lane.id !== 'fl'), 'once it holds a gate the lead decides');
  const sw = sandbox({ deadline: 1, clock: [20000, 17000, 15000, 13000, 11000], args: { target_guards: 't64' },
    replies: { 'mega:author': (() => { let n = 0; return () => ({ lane_id: 'a', tree: '/t', head: `h${++n}`, correctness: 'pass', author_score: 1.0 }); })() } });
  await sw.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/t', head: 'h0', attempts: 0 }, goal: 'g', turn_s: 5400 });
  ok(sw.calls.length === 2 && /"TURN_S":5400/.test(sw.calls[0].prompt), 'a round-1 lane owns a 1.5 h window, not 3 h');

  const idle = sandbox({ replies: { 'mega:plan r3': { lanes: [{ lane_id: 'x', goal: 'g' }] } } });
  idle.lanes().push({ id: 'x', attempts: 9, idle_until: 3 }, { id: 'y', attempts: 9 });
  const r3 = await idle.MEGA_STRATEGY.plan(3, 10, { left: Infinity });
  ok(r3.skip === true, 'a round whose only planned lane is sitting out is skipped, not the end of the run');
  idle.lanes()[1].attempts = 0;
  const r3b = await idle.MEGA_STRATEGY.plan(3, 10, { left: Infinity });
  ok(r3b.directions.map((d) => d.lane.id).join() === 'y', 'the idle lane is not dispatched while another can run');

  console.log('# calibration pools its leases');
  let calN = 0;
  const cp = sandbox({ replies: { 'mega:calibrate': () => (++calN === 1
    ? { positive_control: { control_pairs_pct: [-2.5, -3.4, -5.6, -9.9], null_pairs_pct: [-0.6, 3.6, -0.4, 5.2] } }
    : { positive_control: { control_pairs_pct: [-6, -6.5, -5.5, -6.2], null_pairs_pct: [0.3, -0.2, 0.4, -0.5] } }),
    'mega:verify': good() } });
  await cp.MEGA_STRATEGY.beforeRound(1);
  const cpr2 = await cp.MEGA_STRATEGY.beforeRound(2);
  ok(calN === 2 && !(cpr2 && cpr2.stop), 'a calibration that 4 noisy null pairs fail is pooled with a second lease and passes (MoE v7, 12-05)');

  console.log('# calibration beside round 1; verify inside the window, only above the best');
  const CAL = { positive_control: pc };
  const auth = (scores) => () => { const x = scores.shift(); return { lane_id: 'a', tree: '/e/lanes/a', head: x[0], correctness: 'pass', author_score: x[1] }; };
  const v = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 13500],
    args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': CAL, 'mega:verify': good(), 'mega:author': auth([['h1', 1.003], ['h2', 1.2], ['h2', 1.2]]) } });
  await v.MEGA_STRATEGY.beforeRound(1);
  ok(v.calls.some((c) => c.label === 'mega:calibrate'), 'the positive control starts with round 1, not before the first author');
  const lane = { id: 'a', tree: '/e/lanes/a', head: 'h0', attempts: 0 };
  await v.MEGA_STRATEGY.author(1, { lane, goal: 'g' });
  const vc = v.calls.filter((c) => c.label.startsWith('mega:verify'));
  ok(vc.length === 1 && lane.score > 1.15 && lane.verified_head === 'h2', 'only the head above the best is verified, once, and recorded');
  ok(v.ladder()[3] && v.ladder()[3].head === 'h2' && v.ladder()[3].beats, 'a verified head takes its rung of the fusion ladder');
  const fz = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 16000, 13500], args: { target_guards: 't64', mega_turn_s: 7000 },
    replies: { 'mega:calibrate': CAL, 'mega:verify': (prompt) => (/"CAND_HEAD":"f1"/.test(prompt)
      ? { ...good(), pairs: [...pairs('t64', 208, 219), ...pairs('t32', 170, 180)], launches: [{ case: 't64', base: 8, cand: 1 }] } : good()),
    'mega:author': (() => { const q = [['h2', 1.2, 3], ['f1', 0.95, 1], ['f1', 0.95, 1]];
      return () => { const x = q.shift(); return { lane_id: 'a', tree: '/t', head: x[0], correctness: 'pass', author_score: x[1], launches: x[2] }; }; })() } });
  await fz.MEGA_STRATEGY.beforeRound(1);
  const fl = { id: 'a', tree: '/t', head: 'h0', attempts: 0 };
  await fz.MEGA_STRATEGY.author(1, { lane: fl, goal: 'g' });
  ok(fl.verified_head === 'h2' && fl.score > 1.15 && fz.ladder()[1] && fz.ladder()[1].head === 'f1' && !fz.ladder()[1].beats,
    'a new lowest rung is verified even below the baseline and kept as a stone; the fastest head stays');
  ok(/roles\/verify_engineer\.md, then \/wf\/roles\/_fragments\/verify_engineer_mega\.md/.test(vc[0].prompt),
    'verify reuses the lane verify_engineer role with its mega fragment');
  const bd = v.calls.find((c) => c.label === 'mega:board a');
  ok(bd && /cat >> \/e\/board\.md <<'MEGA_EOF'\n## gate a h2: PASS 1\.1556x, 3 launches; tree \/e\/lanes\/a/.test(bd.prompt),
    'every verdict is written to the board for all authors at once (v10)');
  ok(lane.verdict && lane.verdict.pass && lane.verdict.head === 'h2', 'the lane keeps its last verdict');
  const fzb = fz.calls.find((c) => c.label === 'mega:board a' && /f1/.test(c.prompt));
  ok(fzb && /## gate a f1: fail 0\.9498x, 1 launches \(target/.test(fzb.prompt), 'a failing verdict reaches the board with its reason');
  const nx = sandbox({ deadline: 1, clock: [20000, 17000, 15000], args: { target_guards: 't64' }, replies: { 'mega:author': { lane_id: 'a', tree: '/t', head: 'h2', correctness: 'pass' } } });
  await nx.MEGA_STRATEGY.author(2, { lane: { id: 'a', tree: '/t', head: 'h1', attempts: 3, verdict: { head: 'h1', score: 0.9, pass: false, why: 'target' } }, goal: 'g' });
  ok(/"LAST_VERIFY":\{"head":"h1","score":0\.9,"pass":false,"why":"target"\}/.test(nx.calls[0].prompt), 'the author starts its next turn from its verdict');
  const bad = sandbox({ deadline: 1, clock: [99999, 20000, 18000, 15500, 9999], args: { target_guards: 't64', mega_turn_s: 5000 },
    replies: { 'mega:calibrate': { positive_control: { control_pairs_pct: [-1], null_pairs_pct: [0] } }, 'mega:verify': good(),
      'mega:author': auth([['h1', 1.3], ['h1', 1.3]]) } });
  await bad.MEGA_STRATEGY.beforeRound(1);
  await bad.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/t', head: 'h0', attempts: 0 }, goal: 'g' });
  ok(!bad.calls.some((c) => c.label.startsWith('mega:verify')), 'a failed control accepts nothing');
  ok((await bad.MEGA_STRATEGY.beforeRound(2)).stop === true, 'a failed control stops the run at the next round');

  console.log('# a turn that commits nothing ends the window');
  const nocommit = sandbox({ deadline: 1, clock: [20000, 19900, 19800, 19700], args: { target_guards: 't64', mega_turn_s: 5400 },
    replies: { 'mega:author': () => ({ lane_id: 'a', tree: '/e/lanes/a', head: 'abc1234', correctness: 'pass', author_score: 1.1 }) } });
  const il = { id: 'a', tree: '/e/lanes/a', head: 'abc1234def', attempts: 0 };
  await nocommit.MEGA_STRATEGY.author(1, { lane: il, goal: 'g' });
  ok(nocommit.calls.filter((c) => c.label.startsWith('mega:author')).length === 1, 'a quick turn with an unchanged head (short or full sha) ends the window');
  const longEmpty = sandbox({ deadline: 1, clock: [20000, 18000, 17900], args: { target_guards: 't64', mega_turn_s: 10800 },
    replies: { 'mega:author': () => ({ lane_id: 'a', tree: '/e/lanes/a', head: 'abc1234', correctness: 'pass', author_score: 1.1 }) } });
  await longEmpty.MEGA_STRATEGY.author(1, { lane: { id: 'a', tree: '/e/lanes/a', head: 'abc1234', attempts: 0 }, goal: 'g' });
  ok(longEmpty.calls.filter((c) => c.label.startsWith('mega:author')).length === 2, 'a long turn without a commit (measuring) keeps the window');

  console.log('# a lane keeps its slot for the whole round window');
  const scores = [1.10, 1.25, 1.05];
  const w = sandbox({ deadline: 1, clock: [20000, 18000, 16500, 15000], args: { target_guards: 't64', mega_turn_s: 5400 },
    replies: { 'mega:author': () => ({ lane_id: 'a', tree: '/e/lanes/a', head: `h${scores.length}`, correctness: 'pass',
      author_score: scores.shift() }) } });
  const wl = { id: 'a', tree: '/e/lanes/a', head: '', attempts: 0 };
  await w.MEGA_STRATEGY.author(1, { lane: wl, goal: 'g' });
  ok(w.calls.length === 3 && wl.attempts === 3, 'an author that returns early takes more turns while 15 min of the window remain (D47)');
  const lost = sandbox({ deadline: 1, clock: [20000],
    replies: { 'mega:author': { lane_id: 'a', tree: '/t', head: 'h', correctness: 'pass', author_score: 1.1 } } });
  await lost.MEGA_STRATEGY.author(1, { lane: { id: 'a', attempts: 0 }, goal: 'g' });
  ok(lost.calls.length === 1, 'an unreadable clock (Infinity) ends the window after one turn');
  const one = sandbox({ replies: { 'mega:author': { lane_id: 'a', tree: '/t', head: 'h', correctness: 'pass', author_score: 1.1 } } });
  await one.MEGA_STRATEGY.author(1, { lane: { id: 'a', attempts: 0 }, goal: 'g' });
  ok(one.calls.length === 1, 'without a deadline a lane takes one turn per round');

  console.log('# finalist and install');
  const f = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final a': { ...good(), pairs: [...pairs('t64', 208, 180, 8)] },
    'mega:final b': null, 'mega:install': { ok: true, out: 'deadbeef' } } });
  f.lanes().push({ id: 'b', tree: '/e/lanes/b', verified_head: 'hb', score: 1.3 },
    { id: 'a', tree: '/e/lanes/a', verified_head: 'ha', score: 1.2 });
  await f.MEGA_STRATEGY.beforeRound(1);
  await f.MEGA_STRATEGY.afterLoop();
  ok(f.state().finalWinner && f.state().finalWinner.id === 'a', 'a finalist that fails its re-measure falls to the next');
  ok(f.calls.some((c) => c.label === 'mega:install a' && /rev-parse --verify ha\^{commit}/.test(c.prompt) && /merge -q --ff-only "\$H"/.test(c.prompt) && /ha/.test(c.prompt)),
    'the holding head is fast-forwarded into the workspace');
  const none = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final': null } });
  none.lanes().push({ id: 'b', tree: '/t', verified_head: 'h', score: 1.3 });
  await none.MEGA_STRATEGY.beforeRound(1);
  await none.MEGA_STRATEGY.afterLoop();
  ok(none.state().cumulative === 1 && none.state().finalWinner === null, 'no holding lane leaves the baseline');

  const lad = (ladder) => { const t = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final': () => ({ ...good(), pairs: [...pairs('t64', 208, 180, 8)] }),
    'mega:install': { ok: true, out: 'x' }, 'mega:fused': { ok: true, out: '' } } });
    t.lanes().push({ id: 'a', tree: '/t', verified_head: 'fast', score: 1.30 }); t.setLadder(ladder); return t; };
  const t1 = lad({ 1: { lane: 'a', head: 'one', score: 1.15, beats: true }, 3: { lane: 'a', head: 'fast', score: 1.30, beats: true } });
  await t1.MEGA_STRATEGY.beforeRound(1); await t1.MEGA_STRATEGY.afterLoop();
  const finals = (t) => t.calls.filter((c) => c.label === 'mega:final a').map((c) => (c.prompt.match(/"CAND_HEAD":"(\w+)"/) || [])[1]);
  ok(finals(t1).join() === 'one,fast' && t1.state().finalWinner && Math.abs(t1.state().cumulative - 208 / 180) < 1e-9 &&
    t1.calls.some((c) => c.label === 'mega:fused' && /diff --binary \$\(git -C \/e\/workspace rev-parse HEAD\) one > \/e\/final_fused_patch\.diff/.test(c.prompt)),
    'the fastest head is delivered; the most fused rung that beats the baseline ships beside it as final_fused_patch.diff (user, 12-04)');
  const t2 = lad({ 1: { lane: 'a', head: 'one', score: 0.95, beats: false }, 3: { lane: 'a', head: 'fast', score: 1.30, beats: true } });
  await t2.MEGA_STRATEGY.beforeRound(1); await t2.MEGA_STRATEGY.afterLoop();
  ok(finals(t2)[0] === "fast", 'a fused stone slower than the baseline is not delivered; the fastest is');

  const abj = JSON.stringify({ correctness: 'pass', pairs: pairs('t64', 208, 150, 8).concat(pairs('t32', 170, 130, 8)),
    null_pairs: [{ case: 't64', a_ms: 208, b_ms: 207 }, { case: 't64', a_ms: 207, b_ms: 208 }], launches: [], graph_replay: 'none' });
  const sum = [...abj].reduce((a, c) => (a + c.charCodeAt(0)) % 1000000007, 0);
  const ab = sandbox({ bench: { ab_perf_cmd: "python3 scripts/task_runner.py performance", ab_correct_cmd: 'python3 scripts/task_runner.py correctness' },
    replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum}` }, 'mega:install': { ok: true, out: 'x' } } });
  ab.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await ab.MEGA_STRATEGY.beforeRound(1);
  await ab.MEGA_STRATEGY.afterLoop();
  const fc = ab.calls.find((c) => c.label === 'mega:final a');
  ok(/scripts\/mega_ab\.py --cand-tree \/t --cand-head h1abcdef --perf 'python3 scripts\/task_runner\.py performance'/.test(fc.prompt) &&
    !ab.calls.some((c) => c.label.startsWith('mega:verify')) && ab.state().finalWinner && Math.abs(ab.state().cumulative - 208 / 150) < 1e-9,
    'the finalist is measured by the fixed script, not an agent report');
  const badsum = sandbox({ bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum + 1}` },
    'mega:install': { ok: true, out: 'x' } } });
  badsum.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await badsum.MEGA_STRATEGY.beforeRound(1);
  await badsum.MEGA_STRATEGY.afterLoop();
  ok(badsum.state().finalWinner === null, 'a transcription that fails the checksum installs nothing');

  console.log('# v8: delivery decided by code end to end');
  const tries = sandbox({ bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final c': { ok: true, out: `${abj}\nSUM ${sum}` },
    'mega:final': { ok: true, out: 'garbled' }, 'mega:install': { ok: true, out: 'x' }, 'mega:patch': { ok: true, out: '' } } });
  tries.lanes().push({ id: 'a', tree: '/a', verified_head: 'ha', score: 1.4 }, { id: 'b', tree: '/b', verified_head: 'hb', score: 1.3 },
    { id: 'c', tree: '/c', verified_head: 'hc', score: 1.2 });
  await tries.MEGA_STRATEGY.beforeRound(1); await tries.MEGA_STRATEGY.afterLoop();
  ok(tries.state().finalWinner && tries.state().finalWinner.id === 'c', 'up to three finalists are re-measured before the baseline is delivered');
  ok(tries.calls.filter((c) => c.label === 'mega:reread a').length === 2 && tries.calls.filter((c) => c.label === 'mega:final a').length === 1,
    'a misread result is reread from its file (twice), never re-measured');
  const rr = sandbox({ bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj.replace('150', '140')}\nSUM ${sum}` },
    'mega:reread': { ok: true, out: `${abj}\nSUM ${sum}\n` }, 'mega:install': { ok: true, out: 'x' }, 'mega:patch': { ok: true, out: '' } } });
  rr.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await rr.MEGA_STRATEGY.beforeRound(1); await rr.MEGA_STRATEGY.afterLoop();
  ok(rr.state().finalWinner && Math.abs(rr.state().cumulative - 208 / 150) < 1e-9 && /--out \/e\/final\/a_h1abcde\/ab_result\.txt/.test(rr.calls.find((c) => c.label === 'mega:final a').prompt),
    'a retyped number fails the checksum and the file is read again (MoE replay, 1.40x lost to a transcription, D30)');
  const px = (t) => (t.calls.find((c) => c.label === 'mega:patch') || {}).prompt || '';
  ok(/git --no-pager diff --binary "\$\(git rev-list --max-parents=0 HEAD\)\.\.HEAD" > \/e\/final_patch\.diff/.test(px(rr)), 'the installed head\'s patch is exported by code');
  const emp = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:final': null, 'mega:patch': { ok: true, out: '' } } });
  emp.lanes().push({ id: 'a', tree: '/t', verified_head: 'h', score: 1.3 });
  await emp.MEGA_STRATEGY.beforeRound(1); await emp.MEGA_STRATEGY.afterLoop();
  ok(/^Run EXACTLY[\s\S]*: > \/e\/final_patch\.diff/.test(px(emp)) && !/git --no-pager diff/.test(px(emp)), 'when no finalist holds, the shipped patch is empty');
  ok(/if \(MEGA\) await megaExport\(\);/.test(src) && /const FINAL_PATCH = MEGA \|\| !report \? `\$\{EVAL_DIR\}\/final_patch\.diff`/.test(src),
    'the patch is exported again after Report and Validate checks the code\'s file, not the report\'s choice');

  console.log('# v8: a lane on the task\'s fusion target');
  const ft = sandbox({ args: { target_guards: 't64', mega_fusion_target: 1 }, replies: { 'mega:plan r2': { lanes: [{ lane_id: 'a', goal: 'tune gemm' }, { lane_id: 'b', goal: 'p2p' }] } } });
  ft.lanes().push({ id: 'a', attempts: 9, launches: 4 }, { id: 'b', attempts: 9, launches: 3 });
  const fd = (await ft.MEGA_STRATEGY.plan(2, 10, { left: Infinity })).directions;
  const fb = fd.find((d) => d.lane.id === 'b');
  ok(fb.lane.on_target && /fusion target: 1 launch/.test(fb.goal) && !fd.find((d) => d.lane.id === 'a').lane.on_target,
    'with no lane on the fusion target, the most fused picked lane takes it (MoE: 10 h before anyone tried 1 kernel, D30)');
  ok(/"FUSION_TARGET":1/.test(ft.calls[0].prompt), 'the lead sees the fusion target');
  const ft2 = sandbox({ args: { target_guards: 't64', mega_fusion_target: 1 }, replies: { 'mega:plan r1': { lanes: [{ lane_id: 'one', goal: 'one kernel', on_target: true }, { lane_id: 'lib', goal: 'library' }] },
    'mega:author': { lane_id: 'one', tree: '/t', head: 'h', correctness: 'fail' } } });
  const fd2 = (await ft2.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions;
  ok(fd2[0].goal === 'one kernel' && fd2[0].lane.on_target && !fd2[1].lane.on_target, 'a lane the lead puts on the target keeps its goal');
  await ft2.MEGA_STRATEGY.author(1, fd2[0]);
  ok(/"FUSION_TARGET":1,"ON_TARGET":true/.test(ft2.calls[ft2.calls.length - 1].prompt), 'its author is told the target');
  const nf = sandbox({ replies: { 'mega:plan r1': { lanes: [{ lane_id: 'a', goal: 'g' }] } } });
  ok(!(await nf.MEGA_STRATEGY.plan(1, 12, { left: Infinity })).directions[0].lane.on_target, 'without a fusion target no lane is forced');

  console.log('# the deliverable and launch counts (attn batch 12-04)');
  const ed = sandbox({ analysis: { modifiable_files: ['kernel_src/region.py', 'kernel_src/* (new helper .py / .hip may be added)'] },
    bench: { ab_perf_cmd: 'p' }, replies: { 'mega:calibrate': CAL, 'mega:final': { ok: true, out: `${abj}\nSUM ${sum}` }, 'mega:install': { ok: true, out: 'x' } } });
  ed.lanes().push({ id: 'a', tree: '/t', verified_head: 'h1abcdef', score: 1.35 });
  await ed.MEGA_STRATEGY.beforeRound(1); await ed.MEGA_STRATEGY.afterLoop();
  const efc = ed.calls.find((c) => c.label === 'mega:final a'), ein = ed.calls.find((c) => c.label === 'mega:install a');
  ok(/--base-rev \$\(git -C \/e\/workspace rev-parse HEAD\) --only 'kernel_src\/region\.py,kernel_src'/.test(efc.prompt),
    'the finalist is measured as the base plus its editable-path changes only (dev/ scripts in the lane tree do not count)');
  ok(/diff --binary HEAD "\$H" -- 'kernel_src\/region\.py' 'kernel_src' > \/e\/install_a\.diff/.test(ein.prompt) && !/merge -q --ff-only/.test(ein.prompt),
    'only the deliverable is installed, so the final patch carries no dev files');
  {  // The install command runs on real git (moe-v11: `git apply --allow-empty` does not exist before git 2.35; every install failed).
    const { execSync } = require('child_process');
    const T = fs.mkdtempSync('/tmp/mega_install_'), sh = (c, cwd) => execSync(c, { cwd, encoding: 'utf8', stdio: 'pipe' }).trim();
    const G = '-c user.email=t@t -c user.name=t';
    fs.mkdirSync(`${T}/e/workspace/kernel_src`, { recursive: true });
    fs.writeFileSync(`${T}/e/workspace/kernel_src/region.py`, 'base\n');
    sh(`git init -q && git add -A && git ${G} commit -qm base`, `${T}/e/workspace`);
    sh(`git clone -q ${T}/e/workspace ${T}/t`);
    fs.writeFileSync(`${T}/t/kernel_src/region.py`, 'fast\n'); fs.writeFileSync(`${T}/t/kernel_src/helper.py`, 'h\n');
    fs.mkdirSync(`${T}/t/dev`); fs.writeFileSync(`${T}/t/dev/scratch.py`, 'x\n');
    sh(`git add -A && git ${G} commit -qm cand`, `${T}/t`);
    const real = (prompt, head) => prompt.match(/```bash\n([\s\S]*?)\n```/)[1].replace(/(\s)\/t(?=\s)/g, `$1${T}/t`)
      .replace(/\/e\//g, `${T}/e/`).replace(/h1abcdef/g, head).replace(/commit -q --allow-empty/g, `${G} commit -q --allow-empty`);
    let out = '', err = '';
    try { out = sh(real(ein.prompt, sh('git rev-parse HEAD', `${T}/t`))); } catch (e) { err = String(e.stderr || e.message); }
    ok(!err && /^[0-9a-f]{40}$/.test(out.split('\n').pop()) && fs.readFileSync(`${T}/e/workspace/kernel_src/region.py`, 'utf8') === 'fast\n'
      && fs.existsSync(`${T}/e/workspace/kernel_src/helper.py`) && !fs.existsSync(`${T}/e/workspace/dev`),
      `the install command works on this machine's git and ships kernel_src only${err ? ` (${err.split('\n')[0]})` : ''}`);
    sh(`git ${G} commit -q --allow-empty -m same`, `${T}/t`);   // a head with no change in the editable paths: an empty install still succeeds
    try { err = ''; sh(real(ein.prompt, sh('git rev-parse HEAD', `${T}/t`))); } catch (e) { err = String(e.stderr || e.message); }
    ok(!err, `an install with no editable-path change succeeds (empty commit)${err ? ` (${err.split('\n')[0]})` : ''}`);
    fs.rmSync(T, { recursive: true, force: true });
  }
  const lc = sandbox({ replies: { 'mega:calibrate': CAL, 'mega:verify': () => ({ ...good(), launches: [{ case: 't64', base: '13 kernels', cand: '6 kernels + 1 DtoD memcpy (both ranks)' }] }) } });
  ok(lc.megaGate({ ...good(), launches: [{ case: 't64', base: '8', cand: '9 (+1 memcpy)' }] }, 4).why === 't64: 9 (+1 memcpy) launches',
    'a launch count written as text is still read (first integer) and judged');
  ok(lc.megaGate({ ...good(), launches: [{ case: 't64', base: '8', cand: '7 (+1 memcpy)' }] }, 4).pass, 'a text launch count under the baseline passes');

  console.log('# one loop, lane roles, small fragments');
  ok(/const STRATEGY = MEGA \? MEGA_STRATEGY : null;/.test(src), 'mode=mega is a strategy on the shared round loop');
  ok(!/megaAfter\w+|megaFinish|MEGA_SETUP_SCHEMA|MEGA_BENCH_SCHEMA/.test(src), 'no mega-only phase code remains');
  const frags = ['tech_lead', 'deep_engineer', 'verify_engineer', 'benchmark_engineer']
    .map((r) => path.join(WF, 'roles', '_fragments', `${r}_mega.md`));
  ok(frags.every((f) => fs.existsSync(f)), 'every mega role has its fragment');
  const lines = frags.concat(path.join(WF, 'knowledge', 'mega', 'measure.md'))
    .reduce((n, f) => n + fs.readFileSync(f, 'utf8').split('\n').length, 0);
  ok(lines < 156, `role fragments + measure skill stay small (${lines} lines)`);
  ok(frags.slice(0, 3).every((f) => /other experiments/.test(fs.readFileSync(f, 'utf8'))), 'lead, author and verify are told what a run may read (D45)');
  const refs = frags.flatMap((f) => fs.readFileSync(f, 'utf8').match(/knowledge\/mega\/fusion\/[\w./-]+\.(md|py|h)/g) || []);
  ok(refs.length >= 2 && refs.every((r) => fs.existsSync(path.join(WF, r))), `fusion knowledge the fragments cite exists (${[...new Set(refs)].join(', ')})`);
  ok(block.split('\n').length < 345, `the mega block stays small (${block.split('\n').length} lines)`);

  console.log(failed ? `\nFAIL: ${failed}` : '\nall passed');
  process.exit(failed ? 1 : 0);
})();
