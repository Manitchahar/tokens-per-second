import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { appendFile, cp, lstat, mkdtemp, readFile, readdir } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repo = fileURLToPath(new URL('../../../', import.meta.url));
const legacy = path.join(repo, 'dist');
const revamp = fileURLToPath(new URL('../revamp/dist/', import.meta.url));

async function inventory(root, dir = root) {
  const map = new Map();
  for (const item of await readdir(dir, { withFileTypes: true })) {
    const name = path.join(dir, item.name);
    assert.ok(!item.isSymbolicLink(), 'Symlinks are not allowed in the Pages artifact');
    if (item.isDirectory()) {
      for (const [rel, digest] of await inventory(root, name)) map.set(rel, digest);
    } else {
      assert.ok(item.isFile(), 'Only regular files may be staged');
      const rel = path.relative(root, name).split(path.sep).join('/');
      map.set(rel, createHash('sha256').update(await readFile(name)).digest('hex'));
    }
  }
  return map;
}

const oldFiles = await inventory(legacy);
const revampFiles = await inventory(revamp);
assert.ok(oldFiles.has('index.html') && oldFiles.has('learn/index.html') &&
  oldFiles.has('learn/evaluation/lab-eval/index.html') && oldFiles.has('notebooks/b2-eval.ipynb'),
  'Legacy build not present');
assert.ok(!oldFiles.has('revamp') && ![...oldFiles.keys()].some((name) => name.startsWith('revamp/')), 'Artifact path collision');
assert.ok(revampFiles.has('index.html') && revampFiles.has('capstone/inference-quality-gate/index.html'), 'Revamp build not present');
assert.ok(![...revampFiles.keys()].some((name) => name.startsWith('docs-preview/')), 'Local-only pilot must not be included');
assert.equal([...revampFiles.keys()].filter((name) => name.endsWith('.html')).length, 22);
const staging = await mkdtemp(path.join(process.env.RUNNER_TEMP || os.tmpdir(), 'tokens-per-second-pages-'));
const artifact = path.join(staging, 'site');
await cp(legacy, artifact, { recursive: true, force: false, errorOnExist: true });
await cp(revamp, path.join(artifact, 'revamp'), { recursive: true, force: false, errorOnExist: true });
const staged = await inventory(artifact);
for (const [name, digest] of oldFiles) assert.equal(staged.get(name), digest, 'Legacy output changed: ' + name);
for (const [name, digest] of revampFiles) assert.equal(staged.get('revamp/' + name), digest, 'Revamp output changed: ' + name);
assert.equal(staged.size, oldFiles.size + revampFiles.size);
assert.ok((await lstat(path.join(artifact, 'revamp', 'index.html'))).isFile());
if (process.env.GITHUB_OUTPUT) {
  assert.ok(!/[\r\n]/.test(artifact), 'Could not write a single artifact path');
  await appendFile(process.env.GITHUB_OUTPUT, 'path=' + artifact + '\n', 'utf8');
}
console.log('Staged ' + oldFiles.size + ' byte-identical legacy files and ' + revampFiles.size + ' Revamp files.');
console.log('PAGES_ARTIFACT=' + artifact);
