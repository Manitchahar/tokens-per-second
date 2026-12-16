---
title: "Inference Quality Gate"
description: "Deliver a reproducible baseline-to-candidate case study, a failing control, and evidence that your rollback worked."
---

**Time:** 45–90 minutes after setup. **Prerequisites:** the pinned local lab, one saved baseline, two or more fixed quality cases, and the earlier benchmark walkthrough. Choose **measured GPU** on compatible Linux/NVIDIA hardware or **CPU fixture simulation**. Never present a simulation as measured throughput or an actual serving rollout.

## Predict

You are evaluating one candidate change: maximum active sequences from **1 to 8**. Before running, write down what you expect to improve and what might regress. Set a decision rule in advance: for example, no newly failing quality cases, no failed requests in either controlled benchmark, no more than 10% worse p95 TTFT, and a throughput improvement large enough to be repeatable. Explain your threshold; it is a course exercise, not a universal service target.

## Try

**Optional measured GPU route:** run baseline and candidate sequentially on one machine using the exact saved commands. Confirm readiness and the serving alias after every restart. Use the same vLLM version, Qwen snapshot, request shape, seed, warmups, concurrency, and traffic pattern for each. Use the benchmark command from the earlier lab: random dataset, seed 42, 100 measured attempts, requested 128 input and 32 output tokens, concurrency 8, five warmups. Note actual token lengths and completed/failed requests. Run three baseline/candidate pairs with the same settings, saving each raw report. Compare the observed spread, not only the best run. The [versioned benchmark CLI](https://docs.vllm.ai/en/v0.35.0/benchmarking/cli/) explains which timings are client-observed.

~~~text
evidence/
  run-manifest.md         # UTC, mode, pins, hardware or "not measured", exact commands, decision rule
  server-baseline.json    # same runtime/model/ports, sequence limit 1
  server-candidate.json   # only sequence limit changes to 8
  baseline-{1,2,3}.json  # three measured baseline reports
  tuned-{1,2,3}.json     # three measured candidate reports
  quality-baseline.json  # stable case IDs, independent expected answers, actuals, pass/fail
  quality-candidate.json # same cases and verdict fields
  negative-control.json  # reproduced failure, with its status recorded
  recovery.json          # actual successful request, or explicitly labeled recovered fixture
  release-note.md        # summary, decision, rollback proof, limitations
~~~

Save the same quality cases separately from performance. Inject the broken alias from Lesson 18; then restore the saved baseline and prove recovery as in Lesson 20. **CPU fixture route:** run the four Lesson 19 tests and the Lesson 20 pass → reject → recover exercise. Keep its output, `evidence/cpu-recovery.json`, and a release note with your decision and limits. Mark performance **not measured**. Do not create fake benchmark files or run Lesson 16's live comparator; CPU evidence proves the fixture, not a serving rollout.

## Check your understanding

Award one point per item. A report may safely conclude **reject**, especially with a quality regression or absent GPU measurements.

1. **Reproducible:** Another learner can copy the pinned commands and tell which single setting changed.
2. **Comparable:** Measured runs share a fixed workload and record failures, or the fixture report plainly separates what was and was not measured.
3. **Falsifiable:** Fixed expected quality cases were checked and the intentional bad control failed for the expected reason.
4. **Recoverable:** Restoring the known-good configuration or fixture allowed the same correct client request and quality cases again.
5. **Hand-off ready:** The release note uses measured units where applicable, makes one decision, and names its limits.

## Save your evidence

Deliver the evidence directory, not only the favorable number. **5/5 earns a completion pass even when the rollout decision is no.** Do not give a real rollout the green light based only on CPU fixtures. No live GPU result is assumed by this course page.
