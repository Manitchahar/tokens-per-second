---
title: "Package the pinned setup"
description: "Pin the model and runtime, save two comparable launch configs, and separate startup, liveness, and readiness."
---

**Time:** 20–30 minutes after setup. **Prerequisites:** Bash in your project root, Python 3.12, uv, and the pinned **model-snapshot/** from Build. Use [compatible Linux/NVIDIA hardware](https://docs.vllm.ai/en/v0.35.0/getting_started/installation/gpu/) or take Lesson 19's CPU fixture route.

## Predict

A server that just started can be alive without being ready. A ready server can still advertise the wrong model name. Which check would catch each problem?

## Try

**Practice route:** record the two declared configurations (sequence limits 1 and 8) as simulated and explain the difference between alive, ready, and correct. Lesson 19 tests the response contract without a GPU.

**Optional GPU route:** reuse the environment already pinned in Lesson 5. Save this machine's resolved dependencies; they are not a portable CUDA lockfile.

~~~bash
mkdir -p evidence
test -x .venv/bin/python
source .venv/bin/activate
uv pip freeze > evidence/resolved-dependencies.txt
python --version
vllm --version
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
~~~

Save both launch argument lists with a single deliberate difference: the maximum number of active sequences. They share a loopback-only address and the already-downloaded [Qwen weights revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).

~~~bash
python - <<'PY'
import json
from pathlib import Path

out = Path("evidence")
out.mkdir(exist_ok=True)
common = [
    "vllm", "serve", "model-snapshot",
    "--host", "127.0.0.1", "--port", "8000",
    "--served-model-name", "inference-lab",
    "--load-format", "safetensors", "--dtype", "float16", "--max-model-len", "1024",
]
for name, limit in [("baseline", "1"), ("candidate", "8")]:
    cfg = {
        "vllm": "0.35.0",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "argv": common + ["--max-num-seqs", limit],
    }
    (out / f"server-{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY

# Start the saved baseline in Terminal A; stop it with Ctrl+C.
vllm serve "$PWD/model-snapshot" --served-model-name inference-lab \
  --host 127.0.0.1 --port 8000 --load-format safetensors --dtype float16 \
  --max-model-len 1024 --max-num-seqs 1
~~~

## Check your understanding

From Terminal B, use a bounded startup wait. [Liveness](https://docs.vllm.ai/en/v0.35.0/serving/online_serving/#generation-readiness-check) checks server and engine health; readiness checks whether the engine can generate now. Neither checks your client alias.

~~~bash
base=http://127.0.0.1:8000
deadline=$((SECONDS + 180))
until curl -fs --max-time 3 "$base/health_generate?timeout_s=1" >/dev/null; do
  if (( SECONDS >= deadline )); then echo "Not ready: see server log"; exit 1; fi
  sleep 2
done
curl -fsS --max-time 5 "$base/health" -o /dev/null
curl -fsS --max-time 5 "$base/v1/models" |
  python -c 'import json,sys; assert "inference-lab" in {m["id"] for m in json.load(sys.stdin)["data"]}'
~~~

## Save your evidence

Record UTC, Python, vLLM, accelerator/driver and the two configuration filenames in **evidence/run-manifest.md**. For the fixture route, label the environment **CPU simulation** and mark all GPU fields not measured.
