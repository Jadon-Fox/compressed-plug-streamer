#!/usr/bin/env node
// Day-One Project Isolation & Architectural Purity Firewall for Jadon-Fox/compressed-plug-streamer (Project 6).
// Enforces:
//   1. Zero Python (.py) files anywhere in repository (Rule 04 & Rule 05).
//   2. Zero system-temp paths across code, scripts, and CI workflows.
//   3. Zero cross-project coupling (research-ledger, SSRLDB, HANID, GLNTPR01, BVec, MERCS, MoE exocortex).
//   4. Zero legacy/rejected names (fold-unfold, FUPIN01, p7_ mislabels) or lossy codebooks (GLINT_CELLS, NF8_CELLS).
//   5. Zero inner wall-clock calls (clock_gettime, steady_clock, system_clock, gettimeofday) in runtime code.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SELF_REL = 'scripts/check-project-isolation.mjs';

const SYS_TMP_RE = new RegExp(`\\/${'tmp'}(?:\\/|[\\s'"\`,)\\]]|$)|\\/var\\/${'tmp'}\\b`);

const CROSS_PROJECT_TOKS = [
  'research-' + 'ledger',
  'ssrldb' + '02',
  'ssrl-' + 'db',
  'GLNTPR' + '01',
  'HNIDPR' + '01',
  'hanid_prior_' + 'v1',
  'binary-hanid-' + 'prior',
  'beyond' + 'vectors',
  'BVECV' + '001',
  'Qwen3\\.5-35B-' + 'A3B',
];
const FORBIDDEN_CROSS_PROJECT_RE = new RegExp(`(?:${CROSS_PROJECT_TOKS.join('|')})`, 'i');

const LEGACY_OR_QUANT_TOKS = [
  'GLINT_' + 'CELLS',
  'NF8_' + 'CELLS',
  'Gaussian Location ' + 'INside Tile',
  'glint_' + 'codec',
  'fold-' + 'unfold',
  'fold_' + 'unfold',
  'FUPIN' + '01',
  '\\bp7_' + '[a-z0-9_]+',
];
const FORBIDDEN_LEGACY_RE = new RegExp(`(?:${LEGACY_OR_QUANT_TOKS.join('|')})`, 'i');

const WALL_CLOCK_TOKS = [
  'clock_' + 'gettime',
  'gettimeof' + 'day',
  'steady_' + 'clock',
  'high_resolution_' + 'clock',
  'system_' + 'clock',
  'perf_counter_' + 'ns',
];
const FORBIDDEN_WALL_CLOCK_RE = new RegExp(`\\b(?:${WALL_CLOCK_TOKS.join('|')})\\b`);

function walk(dir, out = []) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name === '.git' || ent.name === 'build' || ent.name.startsWith('.test_scratch')) {
      continue;
    }
    const abs = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      walk(abs, out);
    } else if (ent.isFile()) {
      out.push(abs);
    }
  }
  return out;
}

const violations = [];
const files = walk(ROOT);

for (const abs of files) {
  const rel = path.relative(ROOT, abs).replace(/\\/g, '/');
  if (rel.endsWith('.py')) {
    violations.push(`${rel}: Python (.py) file is forbidden (Rule 04 & Rule 05)`);
    continue;
  }
  if (rel === SELF_REL) continue;

  const isOrgKeeperWorkflow =
    rel === '.github/workflows/project-routing.yml' ||
    rel === '.github/workflows/comment-project-check.yml';

  const isAuditedSurface = !isOrgKeeperWorkflow;
  const text = fs.readFileSync(abs, 'utf8');
  const lines = text.split('\n');

  lines.forEach((line, idx) => {
    const ln = idx + 1;
    if (isAuditedSurface && SYS_TMP_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden system-temp path -> ${line.trim()}`);
    }
    if (isAuditedSurface && FORBIDDEN_CROSS_PROJECT_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden cross-project coupling -> ${line.trim()}`);
    }
    if (isAuditedSurface && FORBIDDEN_LEGACY_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden legacy name, p7_ mislabel, or lossy codebook -> ${line.trim()}`);
    }
    const isHotRuntime =
      rel.startsWith('include/') ||
      rel.startsWith('src/') ||
      rel.startsWith('cuda/') ||
      rel.startsWith('mojo/cps/');
    if (isHotRuntime && FORBIDDEN_WALL_CLOCK_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden wall-clock timer in runtime/kernel path -> ${line.trim()}`);
    }
  });
}

if (violations.length > 0) {
  console.error(`COMPRESSED-PLUG-STREAMER ISOLATION FIREWALL FAILED (${violations.length} violation(s)):`);
  for (const v of violations) {
    console.error(`  - ${v}`);
  }
  process.exit(1);
}

console.log(
  JSON.stringify({
    ok: true,
    project: 'Project 6 — Compressed Plug Streamer',
    zeroPython: true,
    zeroSystemTemp: true,
    zeroCrossProjectCoupling: true,
    zeroLegacyNamesOrLossyCodebooks: true,
    zeroRuntimeWallClocks: true,
    filesAudited: files.length,
  }),
);
