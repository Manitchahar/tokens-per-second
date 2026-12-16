# Starlight lesson pilot

This local experiment tests a more guided way into Tokens per Second. It builds **one new page**. The production site, routing, packages, and full course catalog are unchanged.

## Preview

With Node 24, run these commands from this folder:

```sh
npm ci
npm run build
npm run preview
```

Open <http://127.0.0.1:4331/tokens-per-second/docs-preview/press-enter/>. The preview is loopback-only. Its Next button and library links open the current public course; they are not unfinished pilot pages.

The lesson works in a browser without sign-in, a GPU, or an API key. It reuses the existing RequestJourney and records completion under the existing lesson key. Search indexes only this one pilot lesson.

## Proposed learning path

| Step | First proof you can produce | Status |
| --- | --- | --- |
| 1. Follow one AI request | Explain first-token wait versus streaming with a trace | Built here |
| 2. Measure the four numbers | Compare two runs by latency, throughput, and work that meets the target | Link to current course |
| 3. Run a first model | Serve a prompt and record its first-token wait | Link to current course |
| 4. Explain one bottleneck | Pick a likely cause and test whether an optimization helps | Link to current course |

The current labs, calculators, notes, and deeper topics remain available. Before any wider migration, compare learner completion and comprehension in this lesson with the current lesson; then check links, progress and accessibility on the original lesson URLs.
