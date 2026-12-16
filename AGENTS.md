# Tokens per Second repository guidance

Use [README.md](README.md) for build commands and [AUTHORING.md](AUTHORING.md) for course content.

## Filing pull requests

- Keep each PR focused. Before filing, look for an existing PR for the branch. Verify the remote, intended base, and complete diff against that base; exclude unrelated edits and generated files. For course work, target `zero-to-hero` during the migration; `main` is still the legacy deployed branch. After the migration, use the default branch unless the user requests another base.
- Follow the repository's title style and describe the benefit. Use the [PR template](.github/pull_request_template.md): explain the **Problem** in plain words, summarize the **Change**, then give concrete **Verification**. Name the checks you ran and their results; say what you did not run. For a PR with no permanent tests, say `Tests kept: none` and provide other verification.
- If AI contributed, credit the actual model(s) and harness in the final line, including subagents that wrote changes. Name only what you can verify. If the model is not known, name the harness without guessing a model.
- Check the title, body, and attachments for private data, credentials, and irrelevant details before filing. Open ready for review unless the user asks for a draft. Don't post a follow-up comment unless it serves the user's request. Filing a PR is not permission to merge or deploy.

Reference: [tstack's file-pr skill](https://github.com/t3dotgg/tstack/blob/main/skills/file-pr/SKILL.md).
