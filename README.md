# local-bridge

Point Anthropic-API clients at a model on your own machine. One file, no
dependencies, nothing leaves the laptop.

Claude Code and other tools speak the Anthropic Messages API. Ollama runs open
models locally but speaks its own API. This bridge sits between them on
`127.0.0.1` and translates in both directions, including tool calls and
streaming.

## Quick start

```bash
# 1. a local model
ollama pull qwen3:4b

# 2. the bridge
python3 local_bridge.py --map sonnet=qwen3:4b --map haiku=qwen3:4b

# 3. in a second terminal
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_API_KEY=local
claude
```

The bridge prints the two `export` lines for you when it starts.

## What it does

- `POST /v1/messages` - the Anthropic request shape in, an Anthropic response out.
- `POST /v1/messages/count_tokens` - a rough estimate (characters / 4).
- `GET /v1/models` - the models Ollama has.
- `GET /health` - is the bridge up, is Ollama up.
- Streaming: Ollama NDJSON becomes Anthropic SSE events in the right order.
- Tool calls: Anthropic `tools` become Ollama tools, and Ollama `tool_calls`
  come back as `tool_use` blocks with `toolu_` ids.
- Images: base64 image blocks are passed to Ollama's `images` field.
- Model mapping: `--map haiku=qwen3:4b` matches any requested model name that
  contains `haiku`, longest alias first.

## Example

```bash
curl -s -X POST http://127.0.0.1:8787/v1/messages \
  -H 'content-type: application/json' \
  -d '{"model":"claude-sonnet-4-5","max_tokens":64,
       "messages":[{"role":"user","content":"Say hello."}]}'
```

```json
{"id": "msg_b1fb93d58f8c58fff76a5171", "type": "message", "role": "assistant",
 "model": "qwen3:8b", "content": [{"type": "text", "text": "Hello from local"}],
 "stop_reason": "end_turn", "stop_sequence": null,
 "usage": {"input_tokens": 11, "output_tokens": 3}}
```

That response came from the stub Ollama server used in the tests, with
`--map sonnet=qwen3:8b`. Your text and token counts will differ.

## Model mapping

| Flag | Effect |
|---|---|
| `--model qwen3:4b` | fallback for any request that matches no alias |
| `--map sonnet=qwen3:8b` | a request for `claude-sonnet-4-5` uses `qwen3:8b` |
| `--map haiku=qwen3:4b` | a request for `claude-haiku-4-5` uses `qwen3:4b` |

Matching is case-insensitive and looks for the alias anywhere in the requested
name. The longest alias wins, so `claude-haiku` beats `haiku`.

## Flags

```
--host 127.0.0.1     bind address; loopback only unless --allow-remote
--port 8787          port
--ollama URL         Ollama base URL (default http://127.0.0.1:11434)
--model NAME         fallback model
--map ALIAS=MODEL    repeatable
--verbose            log each request to stderr
--log FILE           append one JSON line per request
--allow-remote       permit a non-loopback bind (not recommended)
```

## Security

- The server binds `127.0.0.1` and refuses any other address without
  `--allow-remote`.
- There is no API key check. Any process on your machine can call it. That is
  the same trust level as Ollama itself.
- Prompts and replies stay on the machine. The only outbound call is to the
  Ollama URL you pass.
- Request bodies are capped at 32 MB.

## Limits

- Tool-call quality depends on the local model. Small models often call the
  wrong tool or write invalid JSON. The bridge passes the call through; it does
  not repair it.
- `count_tokens` is an estimate, not a tokenizer.
- `tool_choice` cannot force a tool in Ollama. The bridge adds one system line
  that asks for the named tool. It is a hint, not a guarantee.
- Prompt caching is not translated.
- A leading reasoning block is removed from the answer. If a reply stops
  inside the reasoning, the visible text is empty. Raise `max_tokens` or use a
  model without reasoning for short replies.

## Built on

- [Ollama](https://github.com/ollama/ollama) - MIT. Runs the model.
- The Anthropic Messages API shape is documented by Anthropic. This project is
  not affiliated with Anthropic or Ollama.

## How it works

`local_bridge.py` is one file. `anthropic_to_ollama` flattens the system prompt,
turns `tool_result` blocks into text with a `[tool_result ...]` prefix, merges
consecutive same-role messages, and maps tools to Ollama's function schema.
`ollama_to_anthropic` does the reverse. `stream_events` is a generator that
turns each NDJSON line into `message_start`, `content_block_*`, `message_delta`
and `message_stop`. The HTTP layer is `http.server.ThreadingHTTPServer` with a
32 MB body cap and a loopback guard.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests use a stub Ollama server on localhost, so no internet is needed.

## Licence

The No-Selling Licence v1.0. Copyright (c) 2026 Quanti. Free to use, not
free to sell. See `LICENSE`.
Commercial use needs a written licence and the credit terms in section 4.

Ollama is MIT. The Anthropic API shape belongs to Anthropic. This is not an
official Anthropic or Ollama product.
