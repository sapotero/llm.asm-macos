import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const dir = process.argv[2];
if (!dir) {
  console.error("usage: node lib/tools/tokidx.mjs <model dir>");
  process.exit(1);
}
const fail = (msg) => {
  console.error(`error: ${msg}`);
  process.exit(1);
};

const tj = JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf8"));
const cfg = JSON.parse(readFileSync(join(dir, "config.json"), "utf8"));
const vocab = tj.model.vocab;
const merges = tj.model.merges;
const added = tj.added_tokens;
const meta = tj.pre_tokenizer?.type === "Metaspace";
if (meta && (tj.pre_tokenizer.replacement !== "▁" || tj.pre_tokenizer.split || tj.normalizer || !tj.model.byte_fallback))
  fail("unsupported Metaspace tokenizer");

const bs = [];
for (let b = 33; b <= 126; b++) bs.push(b);
for (let b = 161; b <= 172; b++) bs.push(b);
for (let b = 174; b <= 255; b++) bs.push(b);
const cs = [...bs];
let extra = 0;
for (let b = 0; b < 256; b++) {
  if (!bs.includes(b)) {
    bs.push(b);
    cs.push(256 + extra++);
  }
}
const decode = new Map(cs.map((c, i) => [c, bs[i]]));
const hexTok = /^<0x([0-9A-F]{2})>$/;

const tokenBytes = (s, id) => {
  if (meta) {
    const h = hexTok.exec(s);
    return h ? Buffer.from([parseInt(h[1], 16)]) : Buffer.from(s.replaceAll("▁", " "), "utf8");
  }
  const out = [];
  for (const ch of s) {
    const b = decode.get(ch.codePointAt(0));
    if (b === undefined) fail(`token ${id} has a character outside the byte alphabet`);
    out.push(b);
  }
  return Buffer.from(out);
};

const nBase = Object.keys(vocab).length;
const nReal = Math.max(nBase, ...added.map((t) => t.id + 1));
const nTok = Math.max(nReal, cfg.vocab_size ?? 0);
const toks = new Array(nTok).fill(Buffer.alloc(0));
const names = new Array(nBase);
for (const [s, id] of Object.entries(vocab)) {
  if (id < 0 || id >= nBase || names[id] !== undefined) fail(`bad vocab id ${id}`);
  names[id] = s;
  toks[id] = tokenBytes(s, id);
}
for (const t of added) {
  if (t.id < nBase ? vocab[t.content] !== t.id : toks[t.id].length) fail(`bad added token id ${t.id}`);
  toks[t.id] = Buffer.from(t.content, "utf8");
}

const b2t = new Uint32Array(256).fill(0xffffffff);
for (let id = 0; id < nBase; id++)
  if (toks[id].length === 1 && (b2t[toks[id][0]] === 0xffffffff || !hexTok.test(names[id]))) b2t[toks[id][0]] = id;
if (meta) for (let b = 0; b < 256; b++) if (b2t[b] === 0xffffffff) fail(`byte ${b} has no single-byte token`);

const synToks = [];
const synMerges = [];
if (meta) {
  const prefixes = new Map();
  for (let id = 0; id < nBase; id++) {
    const s = names[id];
    if (hexTok.test(s) || [...s].length !== 1) continue;
    const b = Buffer.from(s, "utf8");
    if (b.length === 1) continue;
    let left = b2t[b[0]];
    for (let k = 2; k <= b.length; k++) {
      const key = b.toString("latin1", 0, k);
      let mi = k === b.length ? id : prefixes.get(key);
      const fresh = mi === undefined;
      if (fresh) {
        mi = nTok + synToks.length;
        prefixes.set(key, mi);
        synToks.push(b.subarray(0, k));
      }
      if (fresh || k === b.length) synMerges.push([left, b2t[b[k - 1]], mi]);
      left = mi;
    }
  }
}
const allMerges = [
  ...synMerges,
  ...merges.map(([l, r], rank) => {
    const m = [vocab[l], vocab[r], vocab[l + r]];
    if (m.includes(undefined)) fail(`merge ${rank} refers to a missing token`);
    return m;
  }),
];

let htBits = 1;
while (allMerges.length * 2 > 1 << htBits) htBits++;
const htSize = 1 << htBits;
const FIB = 0x9e3779b97f4a7c15n;
const M64 = (1n << 64n) - 1n;
const ht = Buffer.alloc(htSize * 16);
for (let s = 0; s < htSize; s++) ht.writeUInt32LE(0xffffffff, s * 16 + 12);
allMerges.forEach(([li, ri, mi], rank) => {
  const key = (BigInt(li) << 32n) | BigInt(ri);
  let slot = Number(((key * FIB) & M64) >> BigInt(64 - htBits));
  while (ht.readUInt32LE(slot * 16 + 12) !== 0xffffffff) {
    if (ht.readBigUInt64LE(slot * 16) === key) return;
    slot = (slot + 1) & (htSize - 1);
  }
  ht.writeBigUInt64LE(key, slot * 16);
  ht.writeUInt32LE(mi, slot * 16 + 8);
  ht.writeUInt32LE(rank, slot * 16 + 12);
});

const addedIds = Uint32Array.from(
  [...added].sort((a, b) => toks[b.id].length - toks[a.id].length || a.id - b.id).map((t) => t.id),
);

const allToks = [...toks, ...synToks];
const offs = new Uint32Array(allToks.length + 1);
for (let i = 0; i < allToks.length; i++) offs[i + 1] = offs[i] + allToks[i].length;
const blob = Buffer.concat(allToks);

const parts = [
  Buffer.from(offs.buffer),
  blob,
  Buffer.from(b2t.buffer),
  ht,
  Buffer.from(addedIds.buffer),
];
const header = Buffer.alloc(64);
const chunks = [header];
let pos = 64;
const at = [];
for (const p of parts) {
  const pad = (16 - (pos % 16)) % 16;
  chunks.push(Buffer.alloc(pad));
  pos += pad;
  at.push(pos);
  chunks.push(p);
  pos += p.length;
}
[nTok, at[0], at[1], at[2], at[3], htSize - 1, at[4], addedIds.length].forEach((v, i) =>
  header.writeBigUInt64LE(BigInt(v), i * 8),
);
writeFileSync(join(dir, "tokenizer.bin"), Buffer.concat(chunks));
console.log(
  `tokenizer.bin: ${nTok} tokens, ${merges.length} merges, ${synToks.length} synthetic tokens, ${synMerges.length} synthetic merges, ${addedIds.length} added, ${pos} bytes`,
);
