"""Check SSE tool deltas on the server that ITT starts for the chat check."""

import json
import sys
import time
import urllib.error
import urllib.request

from itt_feature_checks import chat_requests


def main():
    endpoint = "http://127.0.0.1:18080"
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{endpoint}/health", timeout=1):
                break
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    else:
        sys.exit("ITT server did not become ready")

    _, _, payload = chat_requests("mistralai/NemoChonk-Flash-422B-A24B-Preview")
    payload["stream"] = True
    request = urllib.request.Request(
        f"{endpoint}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    calls = {}
    finish = None
    done = False
    with urllib.request.urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            print(data.decode(), flush=True)
            if data == b"[DONE]":
                done = True
                break
            for choice in json.loads(data)["choices"]:
                finish = choice["finish_reason"] or finish
                for call in choice["delta"].get("tool_calls") or ():
                    state = calls.setdefault(call["index"], {"name": "", "args": ""})
                    fn = call.get("function") or {}
                    state["name"] += fn.get("name") or ""
                    state["args"] += fn.get("arguments") or ""
    assert done and finish == "tool_calls" and list(calls) == [0], (done, finish, calls)
    assert calls[0]["name"] == "get_weather"
    assert json.loads(calls[0]["args"]) == {"city": "Helsinki"}
    print("PASS: The stream ends with a complete get_weather call for Helsinki.")


if __name__ == "__main__":
    main()
