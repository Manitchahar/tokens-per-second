import assert from 'node:assert/strict';
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { allLessons, lessons, stages } from '../revamp/src/course.mjs';

const docs = fileURLToPath(new URL('../revamp/src/content/docs/', import.meta.url));
const out = fileURLToPath(new URL('../revamp/dist/', import.meta.url));
const base = '/tokens-per-second/revamp/';
const expectedRoutes = new Set(['', ...allLessons.map((item) => item.route)]);

async function list(dir, suffix, root = dir) {
  const children = await readdir(dir, { withFileTypes: true });
  return (await Promise.all(children.map((item) => {
    assert.ok(!item.isSymbolicLink(), 'Unexpected symlink: ' + item.name);
    const file = path.join(dir, item.name);
    if (item.isDirectory()) return list(file, suffix, root);
    if (suffix.test(item.name)) return [path.relative(root, file).split(path.sep).join('/')];
    return [];
  }))).flat();
}

assert.equal(lessons.length, 20);
assert.equal(stages.length, 5);
assert.equal(allLessons.length, 21);
assert.equal(expectedRoutes.size, 22);
for (const stage of stages) assert.equal(lessons.filter((item) => item.stage === stage.id).length, 4);
for (const item of allLessons) assert.match(item.route, /^(lessons|capstone)\/[a-z0-9-]+$/);
const docsFiles = await list(docs, /\.mdx?$/);
const seen = new Map();
for (const file of docsFiles) {
  const key = file.replace(/\.mdx?$/, '').replace(/^index$/, '');
  assert.ok(!seen.has(key), 'Duplicate lesson source: ' + key);
  seen.set(key, file);
}
assert.deepEqual([...seen.keys()].sort(), [...expectedRoutes].sort(), 'Expected twenty authored lessons, a capstone and the guide');
for (const item of allLessons) {
  const source = await readFile(path.join(docs, seen.get(item.route)), 'utf8');
  for (const section of ['Predict', 'Try', 'Check your understanding', 'Save your evidence']) {
    assert.match(source, new RegExp('^## ' + section + '\\s*$', 'm'), item.id + ' missing ' + section);
  }
  assert.ok(source.length >= 650, item.id + ' looks like a placeholder');
  assert.ok(!/^\s*(?:TODO|PLACEHOLDER|COMING SOON)\s*$/m.test(source), item.id + ' contains a publication placeholder');
}
console.log('Verified twenty complete lessons, five stages, and one capstone.');

if (process.argv.includes('--built')) {
  const pages = await list(out, /\.html$/);
  const expectedHtml = [...expectedRoutes].map((route) => (route ? route + '/' : '') + 'index.html');
  assert.deepEqual(pages.sort(), expectedHtml.sort(), 'Unexpected HTML paths in the Revamp build');
  for (const route of expectedRoutes) {
    const html = await readFile(path.join(out, route, 'index.html'), 'utf8');
    assert.ok(html.includes(base), 'Missing GitHub Pages base in ' + route);
    assert.ok(!html.includes('/docs-preview/press-enter/'), 'Local-only pilot leaked into public build');
    const anchors = [...html.matchAll(/href="(\/tokens-per-second\/revamp\/[^"#?]+\/)(?:[#?][^"]*)?"/g)];
    for (const anchor of anchors) {
      const target = anchor[1].slice(base.length).replace(/\/$/, '');
      assert.ok(expectedRoutes.has(target), 'Broken case-sensitive Revamp link from ' + route + ': ' + target);
    }
  }
  console.log('Verified all 22 published HTML paths, GitHub Pages base, and internal route case.');
}
