---
title: "CPU CI and separate GPU evidence"
description: "Use deterministic fixtures to verify the release gate without downloading weights or confusing mock results with GPU benchmarks."
---

**Time:** 15 minutes. **Prerequisites:** Python 3.12, your learner project root, and the response contract from the earlier quality lab. This exercise deliberately needs no vLLM process, network, secrets, or GPU.

## Predict

Which would your release gate allow: a correct label, a malformed JSON label, or an HTTP 404 from a wrong alias? If the status is 200 but the response takes the wrong route, is that a pass?

## Try

Use two independently declared expected labels as a tiny example. Create a `tests` folder in your scratch project, then put this in **tests/test_release_gate.py**. It tests the checker, not the language model. Keep the full held-out quality suite from the previous stage as the actual candidate bar.

~~~python
import json
import unittest

ALIAS = "inference-lab"
EXPECTED = {"refund": "billing", "sign-in": "account"}

def passes(case, status, payload):
    if status != 200 or payload.get("model") != ALIAS:
        return False
    try:
        actual = json.loads(payload["choices"][0]["message"]["content"])
        return actual == {"route": EXPECTED[case]}
    except (TypeError, ValueError, IndexError, KeyError):
        return False

def reply(route, model=ALIAS):
    return {
        "model": model,
        "choices": [{"message": {"content": json.dumps({"route": route})}}],
    }

class ReleaseContract(unittest.TestCase):
    def test_correct_labels(self):
        self.assertTrue(passes("refund", 200, reply("billing")))
        self.assertTrue(passes("sign-in", 200, reply("account")))

    def test_wrong_label_fails_even_with_http_200(self):
        self.assertFalse(passes("refund", 200, reply("account")))

    def test_wrong_alias_or_http_error_fails(self):
        self.assertFalse(passes("refund", 200, reply("billing", "inference-lab-broken")))
        self.assertFalse(passes("refund", 404, {"error": "unknown model"}))

    def test_malformed_response_fails(self):
        self.assertFalse(passes("refund", 200, {"model": ALIAS, "choices": []}))

if __name__ == "__main__":
    unittest.main()
~~~

~~~bash
python -c "from pathlib import Path; Path('evidence').mkdir(exist_ok=True)"
python -m unittest discover -s tests -p 'test_release_gate.py' -v
# Optional evidence, preserving the failing exit status in Bash:
set -o pipefail
python -m unittest discover -s tests -p 'test_release_gate.py' -v 2>&1 | tee evidence/ci-fixture.txt
~~~

## Check your understanding

Expect four passing tests and exit code zero. As a negative control, temporarily make the checker accept every result and rerun: the suite must fail. Restore the checker and verify it passes. In [Python's unittest](https://docs.python.org/3.12/library/unittest.html#command-line-interface), a failure produces a nonzero exit for CI. In your existing pull-request job, run the same discovery command after checkout with Python 3.12. No model install belongs in that CPU job.

## Save your evidence

Record **CPU fixture: response gate tested; GPU not measured**. Only a separate, real serving run may provide measured tokens per second, TTFT, or GPU capacity.
