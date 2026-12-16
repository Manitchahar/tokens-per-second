---
title: "Run the tuned candidate"
description: "Collect comparable results after changing the scheduler limit, not the workload."
---

**Outcome:** Produce a tuned run set beside your baseline run set. **You need:** the two launch commands and the answer-key check. The baseline has already passed the service smoke, and its correctness results are saved.

## Predict

Name one reason the candidate might look better without actually being better. For example, it might be warmer, or it might finish fewer requests. Decide which saved fields expose that mistake before you run anything.

## Try

**Practice route:** write a fair candidate test plan using the frozen workload. Keep the deliberately failing quality fixture from Lesson 14; do not present it as a live candidate run.

**Optional GPU route:** stop only your own test process and relaunch the candidate on the same local address. Wait for the same streaming smoke as before. Run the correctness check separately from load; then restart the candidate before collecting timed results so extra smoke traffic is not a hidden warm-up. Keep the same smoke-then-benchmark sequence used for the baseline, including the five benchmark warm-ups.

```bash
python quality.py evidence/quality-candidate.json
# After correctness passes, run ONE numbered command at a time.
# Stop -> clean candidate start -> pass the same streaming smoke before each.
bash bench.sh tuned-1.json
bash bench.sh tuned-2.json
bash bench.sh tuned-3.json
```

## Check your understanding

Each completed run should account for all 100 attempts. Save the output-token totals too: fewer generated tokens can make an otherwise unfair test look faster. Do not rerun only the slow trials or change the requested lengths, timeouts, or client cap between versions. The [benchmark CLI](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/) defines client concurrency separately from the server scheduler. If the candidate fails to start, logs a memory error, or stops streaming, save that failure and restore the known baseline command. Do not manufacture a missing p95.

## Save your evidence

Keep `quality-candidate.json`, the tuned result files that exist, and any startup or run error. Note whether the candidate can be judged, or whether your result is “could not run under these conditions.”
