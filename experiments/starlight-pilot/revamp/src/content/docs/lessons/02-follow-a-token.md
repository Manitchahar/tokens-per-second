---
title: "Follow a token through the server"
description: "Draw a request timeline and distinguish queueing, prefill, and decode."
---

Prerequisite: the first request trace. A token is a small piece of text the model represents as a number. One word can be one token, part of a token, or several tokens.

## Predict

For the same model and load, would a much longer prompt add work before or after the first token?

## Try

Draw five boxes from left to right: **request arrives → waits in queue → prompt is processed → first token appears → later tokens arrive**. Label the prompt-processing box *prefill* and the last generation steps *decode*. On the simulated request, label prefill 120 ms and the whole first-token wait 245 ms.

## Check your understanding

A longer prompt adds prefill work, before the answer appears. TTFT can also include queueing and the trip to your browser. Faster decode need not improve TTFT. Client timestamps show *when* the answer arrived; to know *why* it was slow, look at server timings.

## Save your evidence

Keep the five-box drawing and circle the stages that can affect first-token time.

## Go deeper

[How tokenizers differ (Hugging Face)](https://huggingface.co/docs/transformers/main/en/tokenizer_summary).
