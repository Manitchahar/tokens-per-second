import { fileURLToPath } from 'node:url';
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import starlight from '@astrojs/starlight';
import { stages, lessons, capstone } from './revamp/src/course.mjs';

const here = (path) => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  root: here('./revamp/'),
  srcDir: here('./revamp/src/'),
  outDir: here('./revamp/dist/'),
  publicDir: here('./revamp/public/'),
  site: 'https://manitchahar.github.io',
  base: '/tokens-per-second/revamp',
  trailingSlash: 'always',
  vite: {
    resolve: { alias: { '@': here('../../src/') }, dedupe: ['react', 'react-dom'] },
  },
  integrations: [
    react(),
    starlight({
      title: 'Tokens per Second',
      disable404Route: true,
      expressiveCode: false,
      customCss: ['./src/styles/course.css'],
      components: {
        PageTitle: './src/components/RevampTitle.astro',
        Pagination: './src/components/RevampPagination.astro',
      },
      sidebar: [
        { label: 'Course guide', items: [{ label: 'Start here', link: '/' }] },
        ...stages.map((stage) => ({
          label: stage.id + '. ' + stage.title,
          collapsed: stage.id !== 1,
          items: [
            ...lessons.filter((lesson) => lesson.stage === stage.id).map((lesson) => ({
              label: lesson.id + ' · ' + lesson.title,
              slug: lesson.route,
            })),
            ...(stage.id === 5 ? [{ label: 'Capstone · ' + capstone.title, slug: capstone.route }] : []),
          ],
        })),
        {
          label: 'Full library',
          collapsed: true,
          items: [
            { label: 'Original course and roadmap', link: 'https://manitchahar.github.io/tokens-per-second/learn/' },
            { label: 'Original labs and projects', link: 'https://manitchahar.github.io/tokens-per-second/labs/' },
            { label: 'Reference cheat sheets', link: 'https://manitchahar.github.io/tokens-per-second/cheatsheets/' },
          ],
        },
      ],
    }),
    mdx(),
  ],
});
