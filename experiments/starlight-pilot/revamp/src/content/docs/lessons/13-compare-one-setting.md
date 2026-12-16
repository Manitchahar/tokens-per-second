---
title: "Change one scheduler limit"
description: "Make a testable prediction before changing how many sequences the server can schedule."
---

**Outcome:** Plan an A/B comparison that can tell you what caused a change. **You need:** the working baseline and its saved measurement table. Leave the baseline server running for Lesson 14.

## Predict

Picture a checkout where the cashier can work on more orders together. The shop might finish more orders per minute, but any one customer may wait longer. vLLM's [sequence limit](https://docs.vllm.ai/en/v0.35.0/cli/serve/#-max-num-seqs) caps how many sequences it can process in a scheduler iteration. It is not the number of clients that can connect. Batching lets multiple sequences share a step. The KV cache holds information for active sequences, so allowing more active work can increase memory pressure. Our client can keep eight requests in flight in both experiments. The server schedules at most one sequence per iteration in the baseline and at most eight in the candidate.

## Try

**Practice route:** on paper, compare two configs whose only difference is max-num-seqs 1 versus 8. Predict a benefit and a memory or latency cost; keep performance as not measured.

**Optional GPU route:** copy your exact working launch command into `evidence/launch-baseline.txt` and `evidence/launch-candidate.txt`. Change just `--max-num-seqs 1` to `--max-num-seqs 8` in the candidate. Compare the files before launching anything.

```bash
diff -u evidence/launch-baseline.txt evidence/launch-candidate.txt
```

## Check your understanding

The only content difference should be the value `1` versus `8`. A diff exit code of 1 means differences were found, as intended. If the model revision, other flags, or launch hardware differ, correct the commands before proceeding. More scheduling slots can improve shared throughput or add memory pressure; low offered load may reveal no difference at all.

## Save your evidence

Save both launch commands. Write your prediction for p95 and throughput, and choose a lab-only p95 ceiling before viewing candidate results. Decide now that failed timed requests or a broken correctness check rule out adoption. If the baseline cannot meet those basic gates, treat it as an investigation, not as a safe release to beat.
