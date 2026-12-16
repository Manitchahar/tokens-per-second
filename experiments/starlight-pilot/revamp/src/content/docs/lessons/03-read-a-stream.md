---
title: "Read a streaming API response"
description: "Recognize the first text event and completion in a streamed API response."
---

Prerequisite: the request timeline. These are simplified fixtures; you won't call a service in this lesson.

## Predict

The first event says the role is `assistant`. Is that the first visible piece of the answer?

## Try

Here is the body of a `POST /v1/chat/completions` request. Find the model alias, the user message, and the setting that enables streaming.

```json
{
  "model": "inference-lab",
  "messages": [{"role": "user", "content": "Name one fruit."}],
  "stream": true
}
```

The server sends HTTP 200 with `Content-Type: text/event-stream`. Reassemble the answer, circle the first event that contains text, and mark the end.

```text
data: {"choices":[{"delta":{"role":"assistant"}}]}

data: {"choices":[{"delta":{"content":"Man"}}]}

data: {"choices":[{"delta":{"content":"go"}}]}

data: [DONE]
```

## Check your understanding

The two text deltas form **Mango**; `Man` is the first visible piece, and `[DONE]` ends this example. A role-only event isn't text. An HTTP success doesn't prove the stream completed or the answer was right. A network chunk can contain part of an event or several events, so assemble complete events before reading the deltas.

## Save your evidence

Keep your marked-up stream and one sentence explaining why you didn't count the role event.

## Go deeper

[Server-sent event format (MDN)](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events).
