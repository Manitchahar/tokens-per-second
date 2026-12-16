---
title: "Give the server an answer key"
description: "Build an independent correctness gate and prove it catches a wrong response."
---

**Outcome:** Catch an incorrect answer even when the HTTP request itself succeeds. **You need:** Python 3 and, only for the live comparison, the unchanged baseline on port 8000. The seeded random prompts measure load; they cannot tell you if a real answer is right.

## Predict

If the server answers quickly with `TOOL` for a banana, which benchmark number would catch it? None. A correctness check needs answers chosen independently of the model. Below, the labels come from the tasks, not from either server's output. Freeze them before looking at results.

## Try

Save this as `quality.py`. It uses the versioned [OpenAI-compatible chat API](https://docs.vllm.ai/en/v0.35.0/serving/online_serving/). Exact matching after trimming and lowercasing is intentional for these tiny contracts; it is not a general measure of language quality.

```python
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

CASES = [
    ("copy", "Reply with only the word RED.", "RED"),
    ("sum", "What is 2 + 3? Reply with the number only.", "5"),
    ("route", "Classify banana as FRUIT or TOOL. Reply with the label only.", "FRUIT"),
]
practice = "--practice-wrong" in sys.argv[2:]
rows = []
for case, prompt, expected in CASES:
    actual, error = "", None
    if practice:
        actual = "TOOL" if case == "route" else expected
    else:
        body = json.dumps({
            "model": "inference-lab", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 20, "stream": False,
        }).encode()
        req = Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                      headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=15) as res:
                actual = json.load(res)["choices"][0]["message"]["content"]
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            error = str(exc)
    passed = error is None and isinstance(actual, str)
    passed = passed and actual.strip().casefold() == expected.casefold()
    rows.append(dict(case=case, expected=expected, actual=actual, error=error, passed=passed))
result = dict(mode="practice" if practice else "live", cases=rows)
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
for row in rows:
    print("PASS" if row["passed"] else "FAIL", row["case"], repr(row["actual"]))
raise SystemExit(0 if all(r["passed"] for r in rows) else 1)
```

## Check your understanding

Run `python quality.py evidence/quality-practice.json --practice-wrong`. It should fail only `route` and exit 1. If you have a real baseline, then run `python quality.py evidence/quality-baseline.json` against it. Practice learners stop after observing the deliberate failure. If a request fails, read its error; if a label fails, keep the mismatch. Fix the service or defer the comparison. Do not change expected labels to match the server.

## Save your evidence

Keep the frozen labels, output and exit codes. The practice run proves the checker can reject a wrong answer. Only the separately labeled live run tells you how the model performed on these three tasks.
