import { execFileSync } from 'node:child_process';
import { SITE } from './site';

// Astro runs this at build time, after the Python sources are converted to .ipynb.
// Only link to Colab if the repository has the same notebook as the download.
function publishedNotebooks() {
  const git = (...args: string[]) =>
    execFileSync('git', args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }).trim();
  try {
    const sha = process.env.GITHUB_SHA || git('rev-parse', '--verify', 'refs/remotes/origin/zero-to-hero');
    if (!/^[a-f0-9]{40}$/.test(sha)) return null;
    const paths = new Set(git('ls-tree', '-r', '--name-only', sha, '--', 'public/notebooks').split('\n'));
    for (const path of git('diff', '--no-ext-diff', '--name-only', sha, '--', 'public/notebooks').split('\n')) {
      paths.delete(path);
    }
    return { sha, paths };
  } catch {
    // A source archive or a local build without Git can still serve the downloads.
    return null;
  }
}

const published = publishedNotebooks();
export function colabUrl(notebook: string) {
  if (!published?.paths.has('public/notebooks/' + notebook)) return null;
  const repo = process.env.GITHUB_REPOSITORY || SITE.repo;
  return 'https://colab.research.google.com/github/' + repo + '/blob/' + published.sha + '/public/notebooks/' + encodeURIComponent(notebook);
}
