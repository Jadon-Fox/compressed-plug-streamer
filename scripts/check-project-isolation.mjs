#!/usr/bin/env node
// Day-One Project Isolation & Architectural Purity Firewall for Jadon-Fox/fold-unfold (Project 6).
// Enforces:
//   1. Zero Python (.py) files on runtime/eval/test paths (Rule 05).
//   2. Zero system-temp paths across code, scripts, and CI workflows.
//   3. Zero research-ledger / SSRLDB / HANID / GLNTPR01 cross-project coupling.
//   4. Zero lossy quantization codebook tables (GLINT_CELLS / NF4_CODEBOOK / Gaussian Location INside Tile).
//   5. Zero inner wall-clock calls (clock_gettime / steady_clock / system_clock / gettimeofday) in runtime code.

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
];
const FORBIDDEN_CROSS_PROJECT_RE = new RegExp(`(?:${CROSS_PROJECT_TOKS.join('|')})`, 'i');

const QUANT_CONTAMINATION_TOKS = [
  'GLINT_' + 'CELLS',
  'NF8_' + 'CELLS',
  'Gaussian Location ' + 'INside Tile',
  'glint_' + 'codec',
];
const FORBIDDEN_QUANT_RE = new RegExp(`(?:${QUANT_CONTAMINATION_TOKS.join('|')})`);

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

  const isCodeOrCi =
    rel.startsWith('include/') ||
    rel.startsWith('src/') ||
    rel.startsWith('cuda/') ||
    rel.startsWith('mojo/') ||
    rel.startsWith('tools/') ||
    rel.startsWith('tests/') ||
    rel.startsWith('scripts/') ||
    (rel.startsWith('.github/workflows/') && !isOrgKeeperWorkflow) ||
    rel === 'Makefile';

  const text = fs.readFileSync(abs, 'utf8');
  const lines = text.split('\n');

  lines.forEach((line, idx) => {
    const ln = idx + 1;
    if (isCodeOrCi && SYS_TMP_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden system-temp path -> ${line.trim()}`);
    }
    if (isCodeOrCi && FORBIDDEN_CROSS_PROJECT_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden research-ledger/HANID/SSRLDB coupling -> ${line.trim()}`);
    }
    if (isCodeOrCi && FORBIDDEN_QUANT_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden legacy quantization codebook symbol -> ${line.trim()}`);
    }
    const isHotRuntime =
      rel.startsWith('include/') ||
      rel.startsWith('src/') ||
      rel.startsWith('cuda/') ||
      rel.startsWith('mojo/fold_unfold/');
    if (isHotRuntime && FORBIDDEN_WALL_CLOCK_RE.test(line)) {
      violations.push(`${rel}:${ln}: forbidden wall-clock timer in runtime/kernel path -> ${line.trim()}`);
    }
  });
}

if (violations.length > 0) {
  console.error(`FOLD-UNFOLD ISOLATION FIREWALL FAILED (${violations.length} violation(s)):`);
  for (const v of violations) {
    console.error(`  - ${v}`);
  }
  process.exit(1);
}

console.log(
  JSON.stringify({
    ok: true,
    project: 'Project 6 — Fold-Unfold',
    zeroPython: true,
    zeroSystemTemp: true,
    zeroResearchLedgerCoupling: true,
    zeroLossyCodebooks: true,
    zeroRuntimeWallClocks: true,
    filesAudited: files.length,
  }),
);
