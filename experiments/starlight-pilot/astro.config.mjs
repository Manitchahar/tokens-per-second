import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import starlight from '@astrojs/starlight';

const source = fileURLToPath(new URL('../../src/', import.meta.url));

export default defineConfig({
  site: 'https://manitchahar.github.io',
  base: '/tokens-per-second',
  trailingSlash: 'always',
  vite: {
    resolve: { alias: { '@': source }, dedupe: ['react', 'react-dom'] },
  },
  integrations: [
    react(),
    starlight({
      title: 'Tokens per Second',
      disable404Route: true,
      expressiveCode: false,
      customCss: ['./src/styles/starlight-pilot.css'],
      sidebar: [
        {
          label: 'Foundations · Pilot',
          items: [{ label: '01 · Follow one AI request', slug: 'docs-preview/press-enter' }],
        },
        {
          label: 'Continue in the current course',
          items: [
            { label: '02 · The four numbers', link: '/learn/big-picture/four-numbers/' },
            { label: '03 · Run your first model', link: '/learn/first-llm/' },
            { label: '04 · How serving works', link: '/learn/kv-cache/' },
          ],
        },
        {
          label: 'Explore the library',
          collapsed: true,
          items: [
            { label: 'Full course map', link: '/learn/' },
            { label: 'Labs and projects', link: '/labs/' },
            { label: 'Cheat sheets', link: '/cheatsheets/' },
          ],
        },
      ],
    }),
    mdx(),
  ],
});
