---
title: "Repeat and explain the tradeoff"
description: "Distinguish a stable result from a lucky run before tuning the server."
---

**Outcome:** Make a small baseline table you can compare against later. **You need:** the script from Lesson 10 and a working server pinned to the baseline launch configuration.

## Predict

If one run looks ten milliseconds faster, would you ship it? First find out how much the same setup moves without a change. Background use, a warmed cache, and a client that cannot keep up can all move the numbers.

## Try

**Practice route:** use a hypothetical three-run table (p95 80/92/84 ms, output 90/88/91 tok/s). Label it invented and explain why it cannot quantify your server.

**Optional GPU route:** repeat the same timed workload twice more. Before each run, use the same restart-and-warm-up procedure as the first run: start the pinned baseline, wait for a passing stream, then let the script run its five warm-ups. If the original run had a different cache state, rerun it symmetrically rather than treating it as equivalent.

```bash
# Run ONE numbered command at a time. Stop -> clean start -> pass the same streaming smoke before each.
bash bench.sh baseline-2.json
bash bench.sh baseline-3.json
```

## Check your understanding

Use one row per run: completed, failed, p95 first-token wait and output tokens per second. Look at the spread, not just the best row. The [benchmark client documentation](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/#-max-concurrency) explains why actual starts can slow below the offered rate when the client has eight requests in flight. Retain the same cap and arrival settings for both variants. If a run never finishes, keep the error, mark it incomplete, and recheck server logs and readiness. Record any deliberate change as a new workload and rerun both variants.

## Save your evidence

Keep the three raw files and `evidence/baseline.md` with the table and a short verdict. You may quote the median of **per-run** p95 values, but label it that way; it is not a pooled p95. Without GPU results, keep simulated values separate and leave the measured table blank.
