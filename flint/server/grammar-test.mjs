import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { loadVocab, createMatcher } from './grammar.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const t0 = performance.now();
const V = loadVocab(root + 'models/flint-v1.1');
console.log(`loadVocab ${(performance.now() - t0).toFixed(0)} ms, ${V.nodes} trie nodes`);

const EOT = 150001, USER = 150003, OBS = 150005, THO = 150006, THC = 150007, TCO = 150010, TCC = 150011, AKO = 150012, AKC = 150013, AVO = 150014, AVC = 150015;
const fixture = JSON.parse(readFileSync(root + 'tests/fixtures/tools/01.json', 'utf8'));
const ids01 = readFileSync(root + 'tests/fixtures/tools/01.ids', 'utf8').trim().split(',').map(Number);
const idsReq = [...ids01.slice(0, ids01.indexOf(THC) + 1), ...ids01.slice(ids01.indexOf(TCO))];
const lat = s => Buffer.from(s, 'utf8').toString('latin1');

function encL(b) {
  const out = [];
  for (let p = 0; p < b.length;) {
    let i = 0, best = -1, bl = 0;
    for (let q = p; q < b.length; q++) {
      let c = i + 1;
      while (c < V.skip[i] && V.label[c] !== b.charCodeAt(q)) c = V.skip[c];
      if (c >= V.skip[i]) break;
      i = c;
      if (V.tok[i] >= 0) { best = V.tok[i]; bl = q - p + 1; }
    }
    if (best < 0) throw new Error(`cannot encode byte ${b.charCodeAt(p)}`);
    out.push(best);
    p += bl;
  }
  return out;
}
const enc = s => encL(lat(s));
const enc1 = s => [...lat(s)].map(c => encL(c)[0]);
const has = (m, id) => (m[id >> 3] >> (id & 7)) & 1;
const allowed = m => { const r = []; for (let b = 0; b < m.length; b++) if (m[b]) for (let id = b * 8; id < b * 8 + 8; id++) if (has(m, id)) r.push(id); return r; };
const assert = (c, msg) => { if (!c) throw new Error(msg); };

function run(opts) {
  const mt = createMatcher(V, opts);
  let cur = null;
  const r = {
    get m() { const x = mt.mask(); if (x) cur = x; return cur; },
    feed(ids, check) {
      for (const id of ids) {
        const m = r.m;
        assert(has(m, id), `id ${id} (${JSON.stringify(V.strs[id] ?? '')}) not in mask`);
        check?.(m, id);
        mt.accept(id);
      }
      return r;
    },
    rejects(ids) { try { r.feed(ids); } catch { return true; } return false; },
    mt,
  };
  return r;
}

const schema = { type: 'json_schema', json_schema: { name: 'p', strict: true, schema: { type: 'object', properties: { name: { type: 'string' }, ids: { type: 'array', items: { type: 'integer' } } }, required: ['name', 'ids'], additionalProperties: false } } };
let failed = false;
function test(name, fn) {
  try { fn(); console.log(`ok ${name}`); } catch (e) { failed = true; console.log(`FAIL ${name}: ${e.message}`); }
}

test('fixture tools/01 under auto and required', () => {
  run({ tools: fixture.tools }).feed(ids01);
  run({ tools: fixture.tools, toolChoice: 'required' }).feed(idsReq);
  assert(run({ tools: fixture.tools, toolChoice: 'required' }).rejects(ids01), 'body text accepted under required');
});

test('mandatory call has an empty body', () => {
  for (const tc of ['required', { type: 'function', function: { name: 'add' } }]) {
    const r = run({ tools: fixture.tools, toolChoice: tc, responseFormat: schema });
    assert(allowed(r.m).join() === `${THO},${TCO}`, 'start: want only <think> and <tool_call>');
    r.feed([THO, ...enc('hmm'), THC]);
    assert(allowed(r.m).join() === `${TCO}`, 'after </think>: want only <tool_call>');
  }
});

test('required forbids stop before a call', () => {
  const r = run({ tools: fixture.tools, toolChoice: 'required' });
  const k = idsReq.indexOf(TCC);
  r.feed(idsReq.slice(0, k + 1), m => assert(!has(m, EOT) && !has(m, USER), 'stop allowed before </tool_call>'));
  assert(has(r.m, OBS) && !has(r.m, EOT), 'after </tool_call>: want 150005 and no 150001');
});

test('named function add', () => {
  const r = run({ tools: fixture.tools, toolChoice: { type: 'function', function: { name: 'add' } } }).feed([TCO]);
  const m = r.m;
  for (let id = 0; id < 150000; id++) if (V.strs[id].startsWith('get')) assert(!has(m, id), `token ${id} starting get allowed`);
  r.feed(enc('add'));
  assert(has(r.m, AKO), '<arg_key> not allowed after add');
  r.feed([AKO, ...enc('a'), AKC, AVO, ...enc('1'), AVC, AKO, ...enc('b'), AKC, AVO, ...enc('2'), AVC, TCC]);
  assert(!has(r.m, TCO) && has(r.m, OBS), 'named function allows a second call');
});

test('strict number argument', () => {
  const tool = { type: 'function', function: { name: 'calc', strict: true, parameters: { type: 'object', properties: { x: { type: 'number' } }, required: ['x'], additionalProperties: false } } };
  const r = run({ tools: [tool] }).feed([TCO, ...enc('calc')]);
  assert(!has(r.m, TCC), '</tool_call> allowed before required x');
  r.feed([AKO, ...enc('x'), AKC, AVO]);
  const m = r.m;
  for (let id = 0; id < 150000; id++) if (/^[A-Za-z]/.test(V.strs[id])) assert(!has(m, id), `letter token ${id} allowed`);
  assert(!has(m, AVC), '</arg_value> allowed on empty number');
  let s = '';
  for (const id of enc1('12.5')) {
    r.feed([id]);
    s += V.strs[id];
    assert(!!has(r.m, AVC) === /^-?(0|[1-9][0-9]*)(\.[0-9]+)?$/.test(s), `</arg_value> wrong after ${s}`);
  }
  r.feed([AVC, TCC, OBS]);
  assert(run({ tools: [tool] }).rejects([TCO, ...enc('calc'), AKO, ...enc('x'), AKC, AVO, ...enc('abc')]), 'letters accepted');
});

test('non-strict tool', () => {
  const tool = { type: 'function', function: { name: 'echo', parameters: { type: 'object', properties: { msg: { type: 'number' } } } } };
  const r = run({ tools: [tool] }).feed([TCO, ...enc('echo')]);
  assert(has(r.m, TCC), '</tool_call> not allowed after name');
  r.feed([AKO, ...enc('msg'), AKC, AVO, ...enc('hello, "world" {'), AVC, TCC, OBS]);
});

test('tool_choice none and no tools', () => {
  for (const opts of [{ tools: fixture.tools, toolChoice: 'none' }, {}]) {
    const r = run(opts).feed(enc('Hello there, friend.'), m => assert(!has(m, TCO) && !has(m, OBS), '<tool_call> allowed'));
    assert(has(r.m, EOT) && has(r.m, USER) && !has(r.m, TCO), 'stop tokens missing');
    r.feed([EOT]);
  }
});

test('json_schema object', () => {
  const r = run({ responseFormat: schema }).feed(enc('{"name": "Bob \\"B\\"", "ids": [1, 22, 333]}'));
  assert(allowed(r.m).join() === `${EOT},${USER}`, 'after document more than stop tokens allowed');
  run({ responseFormat: schema }).feed(enc('{"ids":[],"name":"x"}'));
  assert(run({ responseFormat: schema }).rejects(enc1('{"nme"')), 'wrong key accepted');
  assert(run({ responseFormat: schema }).rejects(enc1('{"ids": [1.5')), 'non-integer accepted');
  assert(run({ responseFormat: schema }).feed(enc('{"name": "a", "ids": []')).rejects(enc1(',')), 'comma accepted with no keys left');
  const r2 = run({ responseFormat: schema }).feed(enc('{"name": "Bob"'));
  assert(r2.rejects(enc('}')), 'missing required key accepted');
  assert(run({ responseFormat: schema }).rejects(enc1('{"name": "a", "name"')), 'repeated key accepted');
});

test('json_object', () => {
  const r = run({ responseFormat: { type: 'json_object' } }).feed(enc('{"a": [1, {"b": null}], "c": "x\\"y"}'));
  assert(allowed(r.m).join() === `${EOT},${USER}`, 'after document more than stop tokens allowed');
  assert(r.rejects(enc('x')) && r.rejects(enc('}')) && r.rejects(enc(' ')), 'trailing garbage accepted');
  assert(run({ responseFormat: { type: 'json_object' } }).rejects(enc1('[1]')), 'non-object accepted');
});

test('tool names with a common prefix', () => {
  const fn = name => ({ type: 'function', function: { name, parameters: { type: 'object', properties: { v: { type: 'string' } } } } });
  const r = run({ tools: [fn('add'), fn('add_all')] }).feed([TCO, ...enc1('add')]);
  assert(has(r.m, AKO) && has(r.m, TCC) && has(r.m, enc('_')[0]), 'add / add_all prefix');
  r.feed([...enc1('_all'), TCC, OBS]);
});

test('unsupported schema keyword is 400', () => {
  let st = 0;
  try { createMatcher(V, { responseFormat: { type: 'json_schema', json_schema: { schema: { type: 'string', pattern: 'x' } } } }); } catch (e) { st = e.status; }
  assert(st === 400, 'no 400');
});

test('no dead ends on random walks', () => {
  const strict = { type: 'function', function: { name: 'put', strict: true, parameters: { type: 'object', properties: { p: { type: 'object', properties: { x: { type: 'integer' }, y: { type: 'array', items: { type: ['string', 'null'] } } }, required: ['x'], additionalProperties: false }, e: { type: 'string', enum: ['on', 'off'] }, n: { type: 'number' } }, required: ['p'], additionalProperties: false } } };
  const configs = [
    { responseFormat: schema },
    { responseFormat: { type: 'json_schema', json_schema: { name: 'q', strict: true, schema: { type: 'object', properties: { name: { type: 'string' }, age: { type: 'integer' } }, required: ['name', 'age'], additionalProperties: false } } } },
    { responseFormat: { type: 'json_object' } },
    { tools: [strict], toolChoice: 'required' },
    { tools: [...fixture.tools, strict], toolChoice: { type: 'function', function: { name: 'put' } } },
    { tools: fixture.tools, responseFormat: { type: 'json_object' } },
  ];
  let seed = 12345;
  const rnd = n => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  for (let w = 0; w < 30; w++) {
    const ci = w % configs.length, r = run(configs[ci]);
    for (let i = 0; i < 200; i++) {
      const ids = allowed(r.m);
      assert(ids.length, `empty mask in config ${ci} after ${i} tokens`);
      const pick = ids.filter(id => id >= 150000 || V.strs[id].length <= 2 && !/[a-z]{2}/i.test(V.strs[id]));
      const from = pick.length && rnd(4) ? pick : ids, id = from[rnd(from.length)];
      r.feed([id]);
      if (id === EOT || id === USER || id === OBS) break;
    }
  }
});

test('mask build time', () => {
  const time = f => { const a = performance.now(); f(); return performance.now() - a; };
  const out = [];
  const one = (name, opts, prefix, again) => {
    const r = run(opts).feed(prefix);
    const cold = time(() => r.mt.mask());
    r.mt.accept(again);
    const memo = time(() => r.mt.mask());
    out.push(`${name} cold ${cold.toFixed(2)} ms memo ${memo.toFixed(4)} ms`);
    assert(cold < 50 && memo < 0.1, `${name} too slow`);
  };
  one('text', {}, enc('Hi'), enc(' there')[0]);
  one('string', { responseFormat: { type: 'json_object' } }, enc1('{"a": "'), enc('y')[0]);
  one('number', { responseFormat: { type: 'json_object' } }, enc1('{"a": 1'), enc('2')[0]);
  console.log(`timing: ${out.join('; ')}`);
});

if (failed) process.exit(1);
console.log('grammar-test ok');
