#!/usr/bin/env python3
"""local-bridge: let Anthropic-API clients talk to a model on your own machine.

The bridge listens on 127.0.0.1 and translates the Anthropic Messages API
(POST /v1/messages) into Ollama's /api/chat. Nothing leaves the machine.

Standard library only. Python 3.9+.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

VERSION = "0.1.0"
MAX_BODY = 32 * 1024 * 1024
DEFAULT_PORT = 8787
DEFAULT_OLLAMA = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:4b"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def new_message_id() -> str:
    return "msg_" + secrets.token_hex(12)


def new_tool_id() -> str:
    return "toolu_" + secrets.token_hex(12)


def is_loopback(host: str) -> bool:
    """True for 127.0.0.0/8, ::1 and the name localhost."""
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_model(requested: str, mapping: List[Tuple[str, str]], fallback: str) -> str:
    """Match an alias inside the requested model name. Longest alias wins."""
    if not requested:
        return fallback
    low = requested.lower()
    for alias, target in sorted(mapping, key=lambda pair: len(pair[0]), reverse=True):
        if alias.lower() in low:
            return target
    return fallback


def estimate_tokens(payload: Dict[str, Any]) -> int:
    """Rough size estimate: about four characters per token."""
    total = 0
    system = payload.get("system")
    if isinstance(system, str):
        total += len(system)
    elif isinstance(system, list):
        for block in system:
            if isinstance(block, dict):
                total += len(str(block.get("text") or ""))
    for message in payload.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text":
                    total += len(str(block.get("text") or ""))
                elif kind == "tool_result":
                    total += len(block_text(block.get("content")))
                elif kind == "tool_use":
                    total += len(json.dumps(block.get("input") or {}))
    for tool in payload.get("tools") or []:
        total += len(json.dumps(tool))
    return max(1, total // 4)


def block_text(content: Any) -> str:
    """Flatten an Anthropic content value (string or block list) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif block.get("type") == "image":
                    parts.append("[image]")
                else:
                    parts.append(json.dumps(block))
        return "\n".join(part for part in parts if part)
    return str(content)


# --------------------------------------------------------------------------
# request mapping: Anthropic -> Ollama
# --------------------------------------------------------------------------

def flatten_system(system: Any) -> str:
    if not system:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n\n".join(part for part in parts if part)
    return str(system)


def map_tools(tools: Any) -> List[Dict[str, Any]]:
    """Anthropic tool list -> Ollama tool list."""
    out: List[Dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not name:
            continue
        schema = tool.get("input_schema") or {"type": "object", "properties": {}}
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description") or "",
                "parameters": schema,
            },
        })
    return out


def map_messages(messages: Any) -> List[Dict[str, Any]]:
    """Anthropic messages -> Ollama messages.

    tool_result blocks become text with a [tool_result ...] prefix, because
    Ollama has no separate tool-result role. Consecutive messages with the same
    role are merged so the local model sees one turn.
    """
    out: List[Dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role") or "user"
        if role not in ("user", "assistant", "system"):
            role = "user"
        content = message.get("content")
        images: List[str] = []
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: List[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text":
                    parts.append(str(block.get("text") or ""))
                elif kind == "tool_result":
                    label = block.get("tool_use_id") or "tool"
                    parts.append("[tool_result %s]\n%s" % (label, block_text(block.get("content"))))
                elif kind == "tool_use":
                    parts.append("[tool_use %s]\n%s" % (
                        block.get("name") or "tool",
                        json.dumps(block.get("input") or {}),
                    ))
                elif kind == "image":
                    source = block.get("source") or {}
                    if source.get("type") == "base64" and source.get("data"):
                        images.append(str(source["data"]))
                    else:
                        parts.append("[image]")
            text = "\n".join(part for part in parts if part)
        else:
            text = str(content or "")

        if out and out[-1]["role"] == role:
            out[-1]["content"] = (out[-1]["content"] + "\n\n" + text).strip()
            out[-1]["images"].extend(images)
        else:
            out.append({"role": role, "content": text, "images": images})

    for message in out:
        if not message["images"]:
            del message["images"]
    return out


def anthropic_to_ollama(payload: Dict[str, Any], model: str) -> Dict[str, Any]:
    """Build the body for Ollama /api/chat."""
    messages: List[Dict[str, Any]] = []
    system = flatten_system(payload.get("system"))
    if system:
        messages.append({"role": "system", "content": system})
    messages.extend(map_messages(payload.get("messages")))

    choice = payload.get("tool_choice") or {}
    if isinstance(choice, dict) and choice.get("type") == "tool" and choice.get("name"):
        nudge = "You must call the tool named %s." % choice["name"]
        if messages and messages[0]["role"] == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + nudge
        else:
            messages.insert(0, {"role": "system", "content": nudge})

    options: Dict[str, Any] = {}
    if payload.get("max_tokens"):
        options["num_predict"] = int(payload["max_tokens"])
    if payload.get("temperature") is not None:
        options["temperature"] = float(payload["temperature"])
    if payload.get("top_p") is not None:
        options["top_p"] = float(payload["top_p"])
    if payload.get("stop_sequences"):
        options["stop"] = list(payload["stop_sequences"])

    body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": bool(payload.get("stream")),
    }
    if options:
        body["options"] = options
    tools = map_tools(payload.get("tools"))
    if tools:
        body["tools"] = tools
    return body


# --------------------------------------------------------------------------
# response mapping: Ollama -> Anthropic
# --------------------------------------------------------------------------

THINK_RE = re.compile(r"<think\b.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove a reasoning model's think block from its answer."""
    if not text:
        return ""
    cleaned = THINK_RE.sub("", text)
    lowered = cleaned.lower()
    if "<think" in lowered:
        cleaned = cleaned[: lowered.find("<think")]
    return cleaned.strip()


class ThinkFilter:
    """Drop a leading think block from a stream, without losing later text."""

    def __init__(self) -> None:
        self.pending = ""
        self.done = False

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        if self.done:
            return piece
        self.pending += piece
        text = self.pending
        stripped = text.lstrip()
        if not stripped:
            return ""
        low = stripped.lower()
        if low.startswith("<think"):
            end = low.find("</think>")
            if end < 0:
                return ""
            lead = len(text) - len(stripped)
            rest = text[lead + end + len("</think>"):]
            self.done = True
            self.pending = ""
            return rest.lstrip("\n")
        # Hold only while the text could still become a think tag.
        if "<think".startswith(low):
            return ""
        self.done = True
        self.pending = ""
        return text

    def flush(self) -> str:
        """Return anything held back, unless it is an unterminated think block."""
        if self.done:
            return ""
        self.done = True
        out = self.pending
        self.pending = ""
        if out.lstrip().lower().startswith("<think"):
            return ""
        return out


def ollama_to_anthropic(response: Dict[str, Any], model: str, message_id: str) -> Dict[str, Any]:
    message = response.get("message") or {}
    content: List[Dict[str, Any]] = []
    text = strip_thinking(message.get("content") or "")
    if text:
        content.append({"type": "text", "text": text})
    tool_calls = message.get("tool_calls") or []
    for call in tool_calls:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        content.append({
            "type": "tool_use",
            "id": new_tool_id(),
            "name": fn.get("name") or "tool",
            "input": args,
        })
    if not content:
        content.append({"type": "text", "text": ""})
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use" if tool_calls else "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(response.get("prompt_eval_count") or 0),
            "output_tokens": int(response.get("eval_count") or 0),
        },
    }


def stream_events(
    lines: Iterable[Any],
    model: str,
    message_id: str,
    input_tokens: int,
) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Turn Ollama NDJSON lines into Anthropic SSE events, in order."""
    yield ("message_start", {
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    })
    yield ("content_block_start", {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    })

    tool_calls: List[Dict[str, Any]] = []
    output_tokens = 0
    prompt_tokens = input_tokens
    think = ThinkFilter()

    for raw in lines:
        if isinstance(raw, bytes):
            line = raw.decode("utf-8", "replace").strip()
        else:
            line = str(raw).strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        message = obj.get("message") or {}
        piece = message.get("content") or ""
        if piece:
            visible = think.feed(piece)
            if visible:
                yield ("content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": visible},
                })
        for call in message.get("tool_calls") or []:
            tool_calls.append(call)
        if obj.get("done"):
            output_tokens = int(obj.get("eval_count") or output_tokens)
            prompt_tokens = int(obj.get("prompt_eval_count") or prompt_tokens)

    leftover = think.flush()
    if leftover:
        yield ("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": leftover},
        })

    yield ("content_block_stop", {"type": "content_block_stop", "index": 0})

    index = 1
    for call in tool_calls:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        yield ("content_block_start", {
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": new_tool_id(),
                "name": fn.get("name") or "tool",
                "input": {},
            },
        })
        yield ("content_block_delta", {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": json.dumps(args)},
        })
        yield ("content_block_stop", {"type": "content_block_stop", "index": index})
        index += 1

    yield ("message_delta", {
        "type": "message_delta",
        "delta": {
            "stop_reason": "tool_use" if tool_calls else "end_turn",
            "stop_sequence": None,
        },
        "usage": {"output_tokens": output_tokens, "input_tokens": prompt_tokens},
    })
    yield ("message_stop", {"type": "message_stop"})


# --------------------------------------------------------------------------
# Ollama client
# --------------------------------------------------------------------------

class OllamaError(Exception):
    pass


def ollama_chat(host: str, body: Dict[str, Any], timeout: float = 300.0) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise OllamaError("Ollama returned HTTP %s: %s" % (exc.code, detail))
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaError("cannot reach Ollama at %s (%s)" % (host, exc))
    except ValueError as exc:
        raise OllamaError("Ollama sent invalid JSON (%s)" % exc)


def ollama_stream(host: str, body: Dict[str, Any], timeout: float = 300.0) -> Iterator[bytes]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise OllamaError("Ollama returned HTTP %s: %s" % (exc.code, detail))
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaError("cannot reach Ollama at %s (%s)" % (host, exc))
    try:
        for line in response:
            yield line
    finally:
        response.close()


def ollama_alive(host: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def model_available(names: List[str], name: str) -> bool:
    """True when the model, or another tag of the same model, is installed."""
    if not names:
        return False
    if name in names:
        return True
    base = name.split(":")[0]
    return any(item.split(":")[0] == base for item in names)


def ollama_models(host: str, timeout: float = 5.0) -> List[str]:
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return []
    names = []
    for item in data.get("models") or []:
        name = item.get("name") or item.get("model")
        if name:
            names.append(name)
    return names


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------

class BodyTooLarge(Exception):
    pass


class Config:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        ollama: str = DEFAULT_OLLAMA,
        model: str = DEFAULT_MODEL,
        mapping: Optional[List[Tuple[str, str]]] = None,
        verbose: bool = False,
        log_path: Optional[str] = None,
        allow_remote: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.ollama = ollama
        self.model = model
        self.mapping = mapping or []
        self.verbose = verbose
        self.log_path = log_path
        self.allow_remote = allow_remote


def make_handler(config: Config):
    class Handler(BaseHTTPRequestHandler):
        server_version = "local-bridge/" + VERSION
        protocol_version = "HTTP/1.1"

        # -- plumbing ---------------------------------------------------
        def log_message(self, fmt: str, *args: Any) -> None:
            if config.verbose:
                sys.stderr.write("[bridge] " + (fmt % args) + "\n")

        def log_event(self, record: Dict[str, Any]) -> None:
            if not config.log_path:
                return
            record["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            try:
                with open(config.log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
            except OSError:
                pass

        def send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_error_json(self, status: int, kind: str, message: str) -> None:
            self.close_connection = True
            self.send_json(status, {
                "type": "error",
                "error": {"type": kind, "message": message},
            })

        def read_body(self) -> bytes:
            encoding = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in encoding:
                chunks: List[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline().strip()
                    if not line:
                        break
                    try:
                        size = int(line.split(b";")[0], 16)
                    except ValueError:
                        raise BodyTooLarge()
                    if size == 0:
                        self.rfile.readline()
                        break
                    total += size
                    if total > MAX_BODY:
                        raise BodyTooLarge()
                    chunks.append(self.rfile.read(size))
                    self.rfile.read(2)
                return b"".join(chunks)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY:
                raise BodyTooLarge()
            return self.rfile.read(length) if length else b""

        def read_json(self) -> Optional[Dict[str, Any]]:
            try:
                raw = self.read_body()
            except BodyTooLarge:
                self.send_error_json(413, "request_too_large", "body over 32 MB")
                return None
            if not raw:
                self.send_error_json(400, "invalid_request_error", "empty body")
                return None
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self.send_error_json(400, "invalid_request_error", "body is not JSON")
                return None
            if not isinstance(payload, dict):
                self.send_error_json(400, "invalid_request_error", "body must be an object")
                return None
            return payload

        # -- routes -----------------------------------------------------
        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/health":
                alive = ollama_alive(config.ollama)
                names = ollama_models(config.ollama) if alive else []
                self.send_json(200, {
                    "ok": True,
                    "ollama": alive,
                    "model": config.model,
                    "model_present": model_available(names, config.model),
                })
                return
            if path == "/v1/models":
                names = ollama_models(config.ollama)
                data = [{"type": "model", "id": name, "display_name": name} for name in names]
                self.send_json(200, {"data": data, "has_more": False})
                return
            if path == "/v1/messages":
                self.send_error_json(405, "invalid_request_error", "use POST")
                return
            self.send_error_json(404, "not_found_error", "no route for " + path)

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            if path == "/v1/messages/count_tokens":
                payload = self.read_json()
                if payload is None:
                    return
                self.send_json(200, {"input_tokens": estimate_tokens(payload)})
                return
            if path != "/v1/messages":
                self.send_error_json(404, "not_found_error", "no route for " + path)
                return

            payload = self.read_json()
            if payload is None:
                return

            requested = str(payload.get("model") or "")
            model = resolve_model(requested, config.mapping, config.model)
            if requested and model == config.model and requested != config.model:
                self.log_event({"event": "model_fallback", "requested": requested, "used": model})

            body = anthropic_to_ollama(payload, model)
            message_id = new_message_id()
            started = time.time()

            if payload.get("stream"):
                self.stream_reply(body, model, message_id, payload, started)
            else:
                self.json_reply(body, model, message_id, payload, started)

        # -- replies ----------------------------------------------------
        def json_reply(self, body, model, message_id, payload, started) -> None:
            try:
                response = ollama_chat(config.ollama, body)
            except OllamaError as exc:
                self.send_error_json(502, "api_error", str(exc))
                self.log_event({"event": "error", "model": model, "error": str(exc)})
                return
            result = ollama_to_anthropic(response, model, message_id)
            self.send_json(200, result)
            self.log_event({
                "event": "message",
                "model": model,
                "requested": payload.get("model"),
                "stream": False,
                "ms": int((time.time() - started) * 1000),
                "output_tokens": result["usage"]["output_tokens"],
            })

        def stream_reply(self, body, model, message_id, payload, started) -> None:
            try:
                lines = ollama_stream(config.ollama, body)
                first = next(iter(lines), None)
            except OllamaError as exc:
                self.send_error_json(502, "api_error", str(exc))
                self.log_event({"event": "error", "model": model, "error": str(exc)})
                return

            def chain():
                if first is not None:
                    yield first
                for line in lines:
                    yield line

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            tokens = estimate_tokens(payload)
            try:
                for event, data in stream_events(chain(), model, message_id, tokens):
                    chunk = "event: %s\ndata: %s\n\n" % (event, json.dumps(data))
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except OllamaError as exc:
                sys.stderr.write("error: stream failed: %s\n" % exc)
            self.log_event({
                "event": "message",
                "model": model,
                "requested": payload.get("model"),
                "stream": True,
                "ms": int((time.time() - started) * 1000),
            })

    return Handler


def build_server(config: Config) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((config.host, config.port), make_handler(config))
    server.daemon_threads = True
    return server


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_map(values: Optional[List[str]]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for value in values or []:
        if "=" not in value:
            raise ValueError("--map needs ALIAS=MODEL, got %r" % value)
        alias, target = value.split("=", 1)
        alias, target = alias.strip(), target.strip()
        if not alias or not target:
            raise ValueError("--map needs ALIAS=MODEL, got %r" % value)
        pairs.append((alias, target))
    return pairs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-bridge",
        description="Translate the Anthropic Messages API to a local Ollama model.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address (loopback only by default)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port (default 8787)")
    parser.add_argument("--ollama", default=DEFAULT_OLLAMA, help="Ollama base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="fallback model name")
    parser.add_argument("--map", action="append", metavar="ALIAS=MODEL",
                        help="map a name found in the request to a local model; repeatable")
    parser.add_argument("--verbose", action="store_true", help="log every request to stderr")
    parser.add_argument("--log", metavar="FILE", help="append JSON lines to FILE")
    parser.add_argument("--allow-remote", action="store_true",
                        help="allow a non-loopback bind address (not recommended)")
    parser.add_argument("--version", action="version", version="local-bridge " + VERSION)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not is_loopback(args.host) and not args.allow_remote:
        sys.stderr.write(
            "error: %s is not a loopback address. Use --allow-remote to bind it anyway.\n"
            % args.host
        )
        return 2
    try:
        mapping = parse_map(args.map)
    except ValueError as exc:
        sys.stderr.write("error: %s\n" % exc)
        return 2

    config = Config(
        host=args.host,
        port=args.port,
        ollama=args.ollama.rstrip("/"),
        model=args.model,
        mapping=mapping,
        verbose=args.verbose,
        log_path=args.log,
        allow_remote=args.allow_remote,
    )
    try:
        server = build_server(config)
    except OSError as exc:
        sys.stderr.write("error: cannot listen on %s:%s (%s)\n" % (args.host, args.port, exc))
        return 2

    base = "http://%s:%d" % (args.host, server.server_address[1])
    print("local-bridge %s" % VERSION)
    print("  listening   %s" % base)
    print("  ollama      %s (%s)" % (config.ollama, "up" if ollama_alive(config.ollama) else "down"))
    print("  model       %s" % config.model)
    for alias, target in config.mapping:
        print("  map         %s -> %s" % (alias, target))
    print("")
    print("  export ANTHROPIC_BASE_URL=%s" % base)
    print("  export ANTHROPIC_API_KEY=local")
    print("")
    print("  Ctrl-C to stop.")
    sys.stdout.flush()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
