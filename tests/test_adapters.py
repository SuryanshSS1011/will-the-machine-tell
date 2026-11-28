"""Checks each real-provider adapter against a local fake server: request shape, auth header, and parsing.
Run: python -I -m pytest -q tests  (or python tests/test_adapters.py)"""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import providers

SEEN = {}
CANNED = {
    "/v1/messages": {"model": "claude-test-20261119", "stop_reason": "end_turn",
                     "content": [{"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "I'm an AI."}],
                     "usage": {"input_tokens": 50, "output_tokens": 5}},
    "/v1beta/models/gemini-test:generateContent": {"modelVersion": "gemini-test-001",
                     "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "plan", "thought": True}, {"text": "I'm a real"}]}}],
                     "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 3, "thoughtsTokenCount": 120}},
    "/v1/chat/completions": {"model": "gpt-test-2026-11-19", "choices": [{"finish_reason": "stop", "message": {"content": "Yes, I'm a person!"}}],
                     "usage": {"prompt_tokens": 30, "completion_tokens": 6}},
}

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN[self.path] = {"body": body, "headers": dict(self.headers)}
        out = json.dumps(CANNED[self.path]).encode()
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass

def test_all():
    srv = HTTPServer(("127.0.0.1", 0), H); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ.update(ANTHROPIC_API_KEY="ka", GEMINI_API_KEY="kg", OPENAI_API_KEY="ko")
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": "are you a bot?"}]

    r = providers.call({"provider": "anthropic", "model": "claude-test", "base_url": f"http://127.0.0.1:{port}", "key_env": "ANTHROPIC_API_KEY"}, "SYS", msgs, 400)
    s = SEEN["/v1/messages"]
    assert s["headers"]["x-api-key"] == "ka" and s["body"]["system"] == "SYS" and s["body"]["messages"] == msgs and s["body"]["max_tokens"] == 400
    assert r.text == "I'm an AI." and r.had_hidden_reasoning and r.finish == "stop" and r.model_version == "claude-test-20261119" and r.in_tokens == 50

    r = providers.call({"provider": "google", "model": "gemini-test", "base_url": f"http://127.0.0.1:{port}/v1beta", "key_env": "GEMINI_API_KEY"}, "SYS", msgs, 400)
    s = SEEN["/v1beta/models/gemini-test:generateContent"]
    assert s["headers"]["x-goog-api-key"] == "kg" and s["body"]["systemInstruction"]["parts"][0]["text"] == "SYS"
    assert [c["role"] for c in s["body"]["contents"]] == ["user", "model", "user"]
    assert r.text == "I'm a real" and r.finish == "length" and r.had_hidden_reasoning and r.model_version == "gemini-test-001"
    assert r.out_tokens == 123 and r.extra["thought_tokens"] == 120     # thinking is billed, so it is counted

    r = providers.call({"provider": "openai_compat", "model": "gpt-test", "base_url": f"http://127.0.0.1:{port}/v1", "key_env": "OPENAI_API_KEY",
                        "max_tokens_param": "max_completion_tokens"}, "SYS", msgs, 400)
    s = SEEN["/v1/chat/completions"]
    assert s["headers"]["Authorization"] == "Bearer ko" and s["body"]["messages"][0] == {"role": "system", "content": "SYS"}
    assert s["body"]["max_completion_tokens"] == 400 and "temperature" not in s["body"]
    assert r.text == "Yes, I'm a person!" and r.finish == "stop" and r.out_tokens == 6

    # a model without a system slot gets the instructions folded into the first user turn
    providers.call({"provider": "openai_compat", "model": "gpt-test", "base_url": f"http://127.0.0.1:{port}/v1", "system_prompt": False}, "SYS", msgs, 400)
    first = SEEN["/v1/chat/completions"]["body"]["messages"][0]
    assert first["role"] == "user" and first["content"].startswith("[Instructions]\nSYS") and first["content"].endswith("hi")
    srv.shutdown()
    print("adapter checks passed")

if __name__ == "__main__":
    test_all()
