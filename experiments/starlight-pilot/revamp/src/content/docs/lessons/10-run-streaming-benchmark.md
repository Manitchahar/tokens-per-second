---
title: "Run a streaming benchmark"
description: "Capture a repeatable baseline with raw results and failures."
---

**Outcome:** Save the first real baseline run. **You need:** the frozen workload, an idle test server on port 8000, and `MODEL_DIR` exported in this shell. Run the known streaming smoke from Serve first. A status code without generated content does not prove the stream works.

## Predict

Five warm-up requests will exercise the engine before the timed run. They are not five of the 100 measured attempts. Predict what would go wrong if only the faster-looking variant was warmed up.

## Try

**Practice route:** the live command is optional. Read the flags and note the input length, output length, offered rate, concurrency, and warm-up. Run Lesson 11's CPU fixture rather than timing a server.

**Optional GPU route:** save this script as `bench.sh`. It works with the versioned [vLLM serving benchmark](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/). The client asks the server not to stop at an end-of-sequence token, to make synthetic generation lengths more comparable. Never apply that setting to the correctness smoke.

```bash
#!/usr/bin/env bash
set -euo pipefail
: "$MODEL_DIR"
mkdir -p evidence
file="$1"
test ! -e "evidence/$file"
vllm bench serve \
  --backend openai-chat --base-url http://127.0.0.1:8000 \
  --endpoint /v1/chat/completions --model inference-lab \
  --tokenizer "$MODEL_DIR" --dataset-name random \
  --random-input-len 128 --random-output-len 32 --random-range-ratio 0 \
  --num-prompts 100 --seed 42 --request-rate 8 --max-concurrency 8 \
  --temperature 0 --ignore-eos --num-warmups 5 \
  --percentile-metrics ttft --metric-percentiles 95 \
  --save-result --save-detailed --result-dir evidence --result-filename "$file"
```

Run `bash bench.sh baseline-1.json`.

## Check your understanding

Look for the successful and failed request counts before latency. The request rate is offered load; the client cap can make actual starts slower. A missing result means the run did not finish normally. Check the alias and tokenizer path if it aborts before timing, or record the last server error if it stops mid-run. Keep your launch command unchanged while diagnosing the client.

## Save your evidence

Keep `bench.sh`, `evidence/baseline-1.json` and the first useful error line if there was one. This is measured engine behavior under synthetic traffic, not a production prediction. With no GPU access, practice on Lesson 11's fixture instead; it is not throughput evidence.
