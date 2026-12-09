"""Tests for local-bridge. No internet access is used."""

import json
import socket
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import local_bridge


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def start_bridge(ollama_url="http://127.0.0.1:9", **kwargs):
    config = local_bridge.Config(host="127.0.0.1", port=0, ollama=ollama_url, **kwargs)
    server = local_bridge.build_server(config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, "http://127.0.0.1:%d" % server.server_address[1]


def stop_bridge(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def post_json(url, payload, timeout=10):
    data = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if name is not None:
            events.append((name, data))
    return events


class FakeOllama(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_body = None

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        data = json.dumps({"models": [{"name": "qwen3:4b"}, {"name": "qwen3:8b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeOllama.last_body = body
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for piece in ["Hello", " from", " local"]:
                line = json.dumps({"message": {"content": piece}, "done": False})
                self.wfile.write((line + "\n").encode())
                self.wfile.flush()
            final = json.dumps({"done": True, "prompt_eval_count": 11, "eval_count": 3})
            self.wfile.write((final + "\n").encode())
            self.wfile.flush()
            return
        payload = {
            "message": {"role": "assistant", "content": "Hello from local"},
            "done": True,
            "prompt_eval_count": 11,
            "eval_count": 3,
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_fake_ollama():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, "http://127.0.0.1:%d" % server.server_address[1]


# --------------------------------------------------------------------------
# request mapping
# --------------------------------------------------------------------------

class RequestMappingTests(unittest.TestCase):
    def test_system_string(self):
        body = local_bridge.anthropic_to_ollama(
            {"system": "Be brief.", "messages": [{"role": "user", "content": "hi"}]},
            "qwen3:4b",
        )
        self.assertEqual(body["messages"][0], {"role": "system", "content": "Be brief."})
        self.assertEqual(body["messages"][1]["content"], "hi")
        self.assertEqual(body["model"], "qwen3:4b")

    def test_system_blocks(self):
        body = local_bridge.anthropic_to_ollama(
            {"system": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}],
             "messages": [{"role": "user", "content": "hi"}]},
            "m",
        )
        self.assertEqual(body["messages"][0]["content"], "One.\n\nTwo.")

    def test_tool_result_flattened(self):
        body = local_bridge.anthropic_to_ollama({
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"},
                ]},
            ],
        }, "m")
        last = body["messages"][-1]["content"]
        self.assertIn("[tool_result toolu_1]", last)
        self.assertIn("18C", last)
        self.assertIn("[tool_use get_weather]", body["messages"][1]["content"])

    def test_tools_mapped(self):
        body = local_bridge.anthropic_to_ollama({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "name": "get_weather",
                "description": "Read the weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }],
        }, "m")
        tool = body["tools"][0]
        self.assertEqual(tool["type"], "function")
        self.assertEqual(tool["function"]["name"], "get_weather")
        self.assertEqual(tool["function"]["parameters"]["properties"]["city"]["type"], "string")

    def test_tool_choice_nudge(self):
        body = local_bridge.anthropic_to_ollama({
            "system": "Be brief.",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "lookup"},
        }, "m")
        self.assertIn("must call the tool named lookup", body["messages"][0]["content"])

    def test_consecutive_roles_merged(self):
        body = local_bridge.anthropic_to_ollama({
            "messages": [
                {"role": "user", "content": "one"},
                {"role": "user", "content": "two"},
                {"role": "assistant", "content": "three"},
            ],
        }, "m")
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][0]["content"], "one\n\ntwo")

    def test_images_passed(self):
        body = local_bridge.anthropic_to_ollama({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
            ]}],
        }, "m")
        self.assertEqual(body["messages"][0]["images"], ["AAAA"])

    def test_options_from_request(self):
        body = local_bridge.anthropic_to_ollama({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "temperature": 0.2,
            "stop_sequences": ["END"],
        }, "m")
        self.assertEqual(body["options"]["num_predict"], 64)
        self.assertEqual(body["options"]["temperature"], 0.2)
        self.assertEqual(body["options"]["stop"], ["END"])


# --------------------------------------------------------------------------
# response mapping
# --------------------------------------------------------------------------

class ResponseMappingTests(unittest.TestCase):
    def test_text_response(self):
        result = local_bridge.ollama_to_anthropic(
            {"message": {"content": "hello"}, "prompt_eval_count": 5, "eval_count": 2},
            "qwen3:4b", "msg_1",
        )
        self.assertEqual(result["type"], "message")
        self.assertEqual(result["role"], "assistant")
        self.assertEqual(result["content"], [{"type": "text", "text": "hello"}])
        self.assertEqual(result["stop_reason"], "end_turn")
        self.assertEqual(result["usage"], {"input_tokens": 5, "output_tokens": 2})

    def test_tool_use_response(self):
        result = local_bridge.ollama_to_anthropic({
            "message": {
                "content": "",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
            },
            "prompt_eval_count": 7,
            "eval_count": 4,
        }, "m", "msg_2")
        self.assertEqual(result["stop_reason"], "tool_use")
        block = result["content"][0]
        self.assertEqual(block["type"], "tool_use")
        self.assertEqual(block["name"], "get_weather")
        self.assertEqual(block["input"], {"city": "Paris"})
        self.assertTrue(block["id"].startswith("toolu_"))

    def test_empty_content_still_has_a_block(self):
        result = local_bridge.ollama_to_anthropic({"message": {"content": ""}}, "m", "msg_3")
        self.assertEqual(result["content"], [{"type": "text", "text": ""}])

    def test_string_arguments_are_parsed(self):
        result = local_bridge.ollama_to_anthropic({
            "message": {"tool_calls": [{"function": {"name": "x", "arguments": '{"a": 1}'}}]},
        }, "m", "msg_4")
        self.assertEqual(result["content"][0]["input"], {"a": 1})


# --------------------------------------------------------------------------
# streaming
# --------------------------------------------------------------------------

class StreamingTests(unittest.TestCase):
    def lines(self):
        return [
            json.dumps({"message": {"content": "Hello"}, "done": False}),
            json.dumps({"message": {"content": " world"}, "done": False}),
            json.dumps({"done": True, "prompt_eval_count": 9, "eval_count": 2}),
        ]

    def test_event_order(self):
        events = list(local_bridge.stream_events(self.lines(), "m", "msg_1", 4))
        names = [name for name, _ in events]
        self.assertEqual(names, [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ])
        text = "".join(
            data["delta"]["text"]
            for name, data in events
            if name == "content_block_delta"
        )
        self.assertEqual(text, "Hello world")

    def test_stream_usage_and_stop(self):
        events = dict(local_bridge.stream_events(self.lines(), "m", "msg_1", 4))
        delta = events["message_delta"]
        self.assertEqual(delta["delta"]["stop_reason"], "end_turn")
        self.assertEqual(delta["usage"]["output_tokens"], 2)
        self.assertEqual(delta["usage"]["input_tokens"], 9)

    def test_stream_tool_call(self):
        lines = [
            json.dumps({"message": {"content": ""}, "done": False}),
            json.dumps({
                "message": {"tool_calls": [{"function": {"name": "lookup", "arguments": {"q": "x"}}}]},
                "done": True,
                "prompt_eval_count": 3,
                "eval_count": 1,
            }),
        ]
        events = list(local_bridge.stream_events(lines, "m", "msg_1", 3))
        names = [name for name, _ in events]
        self.assertEqual(names.count("content_block_start"), 2)
        starts = [data for name, data in events if name == "content_block_start"]
        self.assertEqual(starts[1]["content_block"]["type"], "tool_use")
        self.assertEqual(starts[1]["content_block"]["name"], "lookup")
        delta = [data for name, data in events if name == "message_delta"][0]
        self.assertEqual(delta["delta"]["stop_reason"], "tool_use")

    def test_bad_json_lines_are_skipped(self):
        lines = ["not json", json.dumps({"message": {"content": "ok"}, "done": True})]
        events = list(local_bridge.stream_events(lines, "m", "msg_1", 1))
        text = "".join(
            data["delta"]["text"] for name, data in events if name == "content_block_delta"
        )
        self.assertEqual(text, "ok")


# --------------------------------------------------------------------------
# model mapping and helpers
# --------------------------------------------------------------------------

class ModelTests(unittest.TestCase):
    def test_longest_alias_wins(self):
        mapping = [("haiku", "qwen3:4b"), ("claude-haiku", "qwen3:8b")]
        self.assertEqual(
            local_bridge.resolve_model("claude-haiku-4-5", mapping, "fallback"),
            "qwen3:8b",
        )

    def test_case_insensitive_match(self):
        mapping = [("Sonnet", "qwen3:8b")]
        self.assertEqual(
            local_bridge.resolve_model("CLAUDE-SONNET-4", mapping, "fallback"),
            "qwen3:8b",
        )

    def test_fallback_when_no_alias(self):
        self.assertEqual(
            local_bridge.resolve_model("gpt-4", [("sonnet", "qwen3:8b")], "qwen3:4b"),
            "qwen3:4b",
        )

    def test_estimate_tokens(self):
        payload = {"system": "a" * 400, "messages": [{"role": "user", "content": "b" * 400}]}
        self.assertEqual(local_bridge.estimate_tokens(payload), 200)
        self.assertEqual(local_bridge.estimate_tokens({}), 1)

    def test_is_loopback(self):
        self.assertTrue(local_bridge.is_loopback("127.0.0.1"))
        self.assertTrue(local_bridge.is_loopback("::1"))
        self.assertTrue(local_bridge.is_loopback("localhost"))
        self.assertFalse(local_bridge.is_loopback("0.0.0.0"))
        self.assertFalse(local_bridge.is_loopback("192.168.1.10"))

    def test_parse_map(self):
        self.assertEqual(local_bridge.parse_map(["a=b", "c=d"]), [("a", "b"), ("c", "d")])
        with self.assertRaises(ValueError):
            local_bridge.parse_map(["nope"])

    def test_main_refuses_remote_bind(self):
        self.assertEqual(local_bridge.main(["--host", "0.0.0.0"]), 2)

    def test_main_rejects_bad_map(self):
        self.assertEqual(local_bridge.main(["--map", "nope"]), 2)


# --------------------------------------------------------------------------
# HTTP surface
# --------------------------------------------------------------------------

class HttpTests(unittest.TestCase):
    def test_health_when_ollama_down(self):
        server, thread, base = start_bridge()
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as response:
                body = json.loads(response.read().decode())
            self.assertTrue(body["ok"])
            self.assertFalse(body["ollama"])
        finally:
            stop_bridge(server, thread)

    def test_unknown_path_404(self):
        server, thread, base = start_bridge()
        try:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + "/nope", timeout=5)
            self.assertEqual(caught.exception.code, 404)
        finally:
            stop_bridge(server, thread)

    def test_get_on_messages_405(self):
        server, thread, base = start_bridge()
        try:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + "/v1/messages", timeout=5)
            self.assertEqual(caught.exception.code, 405)
        finally:
            stop_bridge(server, thread)

    def test_count_tokens(self):
        server, thread, base = start_bridge()
        try:
            status, body = post_json(base + "/v1/messages/count_tokens", {
                "messages": [{"role": "user", "content": "x" * 400}],
            })
            self.assertEqual(status, 200)
            self.assertEqual(body["input_tokens"], 100)
        finally:
            stop_bridge(server, thread)

    def test_body_too_large(self):
        server, thread, base = start_bridge()
        try:
            port = server.server_address[1]
            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            sock.sendall(
                b"POST /v1/messages HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 999999999\r\n\r\n"
            )
            data = sock.recv(4096)
            sock.close()
            self.assertIn(b"413", data.split(b"\r\n")[0])
        finally:
            stop_bridge(server, thread)

    def test_bad_json_400(self):
        server, thread, base = start_bridge()
        try:
            request = urllib.request.Request(
                base + "/v1/messages", data=b"{nope",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(caught.exception.code, 400)
        finally:
            stop_bridge(server, thread)

    def test_ollama_down_returns_502(self):
        server, thread, base = start_bridge()
        try:
            status, body = post_json(base + "/v1/messages", {
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(status, 502)
            self.assertEqual(body["type"], "error")
        finally:
            stop_bridge(server, thread)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.ollama_server, self.ollama_thread, self.ollama_url = start_fake_ollama()
        self.bridge, self.bridge_thread, self.base = start_bridge(
            ollama_url=self.ollama_url,
            model="qwen3:4b",
            mapping=[("sonnet", "qwen3:8b")],
        )

    def tearDown(self):
        stop_bridge(self.bridge, self.bridge_thread)
        self.ollama_server.shutdown()
        self.ollama_server.server_close()
        self.ollama_thread.join(timeout=5)

    def test_non_stream_message(self):
        status, body = post_json(self.base + "/v1/messages", {
            "model": "claude-sonnet-4-5",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["model"], "qwen3:8b")
        self.assertEqual(body["content"][0]["text"], "Hello from local")
        self.assertEqual(body["usage"]["input_tokens"], 11)
        self.assertEqual(FakeOllama.last_body["model"], "qwen3:8b")

    def test_stream_message(self):
        request = urllib.request.Request(
            self.base + "/v1/messages",
            data=json.dumps({
                "model": "claude-sonnet-4-5",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            self.assertEqual(response.headers.get("Content-Type"), "text/event-stream")
            text = response.read().decode()
        events = parse_sse(text)
        names = [name for name, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-1], "message_stop")
        self.assertIn("content_block_delta", names)
        text_out = "".join(
            data["delta"]["text"] for name, data in events
            if name == "content_block_delta" and data["delta"]["type"] == "text_delta"
        )
        self.assertEqual(text_out, "Hello from local")

    def test_models_endpoint(self):
        with urllib.request.urlopen(self.base + "/v1/models", timeout=5) as response:
            body = json.loads(response.read().decode())
        ids = [item["id"] for item in body["data"]]
        self.assertIn("qwen3:4b", ids)

    def test_health_when_ollama_up(self):
        with urllib.request.urlopen(self.base + "/health", timeout=5) as response:
            body = json.loads(response.read().decode())
        self.assertTrue(body["ollama"])
        self.assertIn("model_present", body)
        self.assertTrue(body["model_present"])


OPEN = "<" + "think>"
CLOSE = "<" + "/think>"


class ThinkTests(unittest.TestCase):

    def test_strip_closed_block(self):
        raw = OPEN + "\nThe user said hi." + CLOSE + "\n\nHello there."
        self.assertEqual(local_bridge.strip_thinking(raw), "Hello there.")

    def test_strip_unclosed_block_keeps_nothing_after(self):
        self.assertEqual(local_bridge.strip_thinking(OPEN + "\nstill going"), "")

    def test_filter_passes_normal_text(self):
        f = local_bridge.ThinkFilter()
        self.assertEqual(f.feed("Hello"), "Hello")
        self.assertEqual(f.feed(" again"), " again")

    def test_filter_holds_a_partial_tag(self):
        f = local_bridge.ThinkFilter()
        self.assertEqual(f.feed("<thi"), "")
        self.assertEqual(f.feed("nk>plan" + CLOSE + "Hi"), "Hi")

    def test_filter_flush_drops_unclosed_think(self):
        f = local_bridge.ThinkFilter()
        self.assertEqual(f.feed(OPEN + "\ncut off"), "")
        self.assertEqual(f.flush(), "")
        self.assertEqual(f.flush(), "")

    def test_stream_events_drop_think(self):
        lines = [
            json.dumps({"message": {"content": OPEN}, "done": False}),
            json.dumps({"message": {"content": "secret plan"}, "done": False}),
            json.dumps({"message": {"content": CLOSE}, "done": False}),
            json.dumps({"message": {"content": "Hello"}, "done": True, "eval_count": 3}),
        ]
        events = list(local_bridge.stream_events(lines, "m", "msg_1", 5))
        text = "".join(
            d["delta"]["text"] for name, d in events
            if name == "content_block_delta"
        )
        self.assertEqual(text, "Hello")

    def test_stream_events_unclosed_think_is_dropped(self):
        lines = [
            json.dumps({"message": {"content": OPEN}, "done": False}),
            json.dumps({"message": {"content": "cut off"}, "done": True}),
        ]
        events = list(local_bridge.stream_events(lines, "m", "msg_1", 5))
        text = "".join(
            d["delta"]["text"] for name, d in events
            if name == "content_block_delta"
        )
        self.assertEqual(text, "")


if __name__ == "__main__":
    unittest.main()
