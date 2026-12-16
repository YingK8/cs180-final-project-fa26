"""Local patch (not the authors'): every LLM and image call goes through the opencode gateway.

The key is read from the environment variable OPENCODE_API_KEY at call time and is never written anywhere.
Every call is timed and appended to the JSONL file named by TTG_CALL_LOG (with the stage named by TTG_STAGE).
"""
import base64
import json
import os
import time
from types import SimpleNamespace

import httpx
import openai

CHAT_BASE_URL = "https://opencode.ai/zen/v1"
IMAGE_URL = "https://opencode.ai/inference/xai/v1/images"   # Grok Imagine; seedream-5.5 is refused by the gateway (provider trains on request data)

# the authors' model id -> the gateway's
MODEL_MAP = {
    "openai/gpt-4.1": "gpt-5.5",
    "openai/gpt-5": "gpt-5.5",
    "google/gemini-2.5-pro": "gemini-4-carbon",
    "doubao-seed-1-6-thinking-250715": "gemini-4-carbon",   # Doubao's VLM (top-view boxes); not offered either
    "doubao-seedream-4-0-250828": "grok-imagine-image-2.0",
}


def record(kind, asked, model, started, ok, note=""):
    path = os.environ.get("TTG_CALL_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"stage": os.environ.get("TTG_STAGE", ""), "kind": kind, "asked_model": asked, "model": model,
                                "seconds": round(time.time() - started, 3), "ok": ok, "note": note}) + "\n")


def chat_client(proxy_url=None):
    client = openai.OpenAI(api_key=os.environ["OPENCODE_API_KEY"], base_url=CHAT_BASE_URL, max_retries=0, timeout=600,
                           http_client=httpx.Client(transport=httpx.HTTPTransport(proxy=proxy_url or None), timeout=600))
    create = client.chat.completions.create

    def timed_create(*args, model, **kwargs):
        mapped, started = MODEL_MAP[model], time.time()
        try:
            response = create(*args, model=mapped, **kwargs)
        except Exception as problem:
            record("llm", model, mapped, started, False, type(problem).__name__)
            raise
        record("llm", model, mapped, started, True)
        return response

    client.chat.completions.create = timed_create
    return client


def generate_image(model, prompt, image=None, size="2K", **_ignored):
    """Stands in for Ark.images.generate: text to image, or an edit when `image` (data URLs) is given.
    Returns what the callers read: .data[0].url, here a data URL (see fetch)."""
    mapped, started = MODEL_MAP[model], time.time()
    body = {"model": mapped, "prompt": prompt, "response_format": "b64_json"}
    if image:   # xAI's edit endpoint: "image" for one reference, "images" for several (step 2 sends two)
        image = [image] if isinstance(image, str) else image
        refs = [{"url": url, "type": "image_url"} for url in image]
        body.update({"image": refs[0]} if len(refs) == 1 else {"images": refs})
    try:
        reply = httpx.post(IMAGE_URL + ("/edits" if image else "/generations"), json=body, timeout=600,
                           headers={"Authorization": "Bearer " + os.environ["OPENCODE_API_KEY"]})
        if reply.status_code != 200:
            raise RuntimeError(f"image call failed: HTTP {reply.status_code} {reply.text[:500]}")
        first = reply.json()["data"][0]
        url = first.get("url") or "data:image/png;base64," + first["b64_json"]
    except Exception as problem:
        record("image", model, mapped, started, False, str(problem)[:200])
        raise
    record("image", model, mapped, started, True, "edit" if image else "text-to-image")
    return SimpleNamespace(data=[SimpleNamespace(url=url)])


def fetch(url, timeout=120):
    """requests.get for the URL generate_image returned (a data URL, or a real one)."""
    if url.startswith("data:"):
        return SimpleNamespace(status_code=200, content=base64.b64decode(url.split(",", 1)[1]))
    reply = httpx.get(url, timeout=timeout, follow_redirects=True)
    return SimpleNamespace(status_code=reply.status_code, content=reply.content)


class Ark:
    """Stands in for volcenginesdkarkruntime.Ark (the callers' base_url and api_key are ignored)."""

    def __init__(self, **_ignored):
        self.images = SimpleNamespace(generate=generate_image)
        self.chat = chat_client().chat


# ---- Claude CLI stand-in for every chat and VLM call (the opencode balance ran out) ----
import subprocess
import tempfile

CLAUDE_MODEL = os.environ.get("TTG_CLAUDE_MODEL", "claude-opus-5-5")


def _claude_reply(messages, model, json_mode):
    """One `claude -p` call for a chat-completions message list. Images (data URLs) go to temp files that Claude reads."""
    started, folder, parts, count = time.time(), tempfile.mkdtemp(prefix="ttg_claude_"), [], 0
    for message in messages:
        content = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
        for item in content:
            if item.get("type") == "text":
                parts.append(f"[{message['role']}]\n{item['text']}")
            elif item.get("type") == "image_url":
                url = item["image_url"]["url"]
                count += 1
                path = os.path.join(folder, f"image_{count}.png")
                with open(path, "wb") as f:
                    f.write(base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else httpx.get(url, timeout=120).content)
                parts.append(f"[image {count}: read the file {path} with the Read tool]")
    prompt = ("Answer the request below exactly as an API model would: output only the answer text, nothing else."
              + (" The answer must be one valid JSON object." if json_mode else "")
              + (f" First read all {count} image files named below." if count else "") + "\n\n" + "\n\n".join(parts))
    done = subprocess.run(["claude", "-p", "--model", CLAUDE_MODEL, "--allowedTools", "Read", "--output-format", "text"],
                          input=prompt, capture_output=True, text=True, timeout=900, cwd=folder)
    text = done.stdout.strip()
    if json_mode and text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1].rsplit("```", 1)[0].strip() if "\n" in text else text
    ok = done.returncode == 0 and bool(text)
    record("llm", model, CLAUDE_MODEL, started, ok, "claude-cli" + ("" if ok else " " + done.stderr[-200:]))
    if not ok:
        raise RuntimeError(f"claude -p failed: {done.stderr[-500:]}")
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def claude_chat_client(proxy_url=None):
    def create(*args, model, messages, response_format=None, **_ignored):
        return _claude_reply(messages, model, (response_format or {}).get("type") == "json_object")
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


if os.environ.get("TTG_USE_CLAUDE_CLI"):
    chat_client = claude_chat_client
