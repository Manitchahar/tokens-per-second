---
title: "Calculate timing in Python"
description: "Calculate first-token delay and the mean gap between later tokens in Python."
---

Use Python 3 if you have it; no packages are needed. If you're using only a browser, calculate by hand and mark execution pending.

## Predict

If only the last token arrives 10 ms later, does TTFT change? Does the average gap?

## Try

Save this as `trace_metrics.py`, then run `python3 trace_metrics.py` (or `py trace_metrics.py` on Windows).

```python
events = {"request_ms": 0, "token_ms": [245, 270, 295, 320], "prefill_ms": 120}
tokens = events["token_ms"]
assert len(tokens) >= 2

ttft = tokens[0] - events["request_ms"]
gaps = []
for i in range(1, len(tokens)):
    gaps.append(tokens[i] - tokens[i - 1])
tpot = sum(gaps) / len(gaps)

assert ttft == 245 and tpot == 25
print(f"TTFT: {ttft} ms")
print(f"TPOT: {tpot:g} ms")
print(f"Prefill: {events['prefill_ms']} ms")
```

## Check your understanding

Expect **245 ms, 25 ms, 120 ms** in that order. Change 320 to 330. TTFT stays the same, but the mean gap rises to about 28.33 ms, so the assertion should fail. Restore 320 and run again. If nothing changes, check that you saved and ran the intended file.

## Save your evidence

Keep the script and the passing, failing, and restored outputs. Don't mark a hand calculation as a Python run.
