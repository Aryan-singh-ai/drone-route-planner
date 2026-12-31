"""LLM provider adapters with one common interface.

chat(messages, tools) -> {"content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
Messages use the OpenAI chat format internally. Selected by LLM_PROVIDER (openai | ollama | scripted).
"""
import json
import os
import urllib.error
import urllib.request


class ProviderError(RuntimeError):
    pass


def _post(url, payload, headers, timeout):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:  # keep the server's explanation (bad key, unknown model, no tools)
        body = exc.read().decode(errors="replace")[:500]
        raise ProviderError(f"HTTP {exc.code} from {url}: {body}") from None
    except Exception as exc:  # network or JSON errors
        raise ProviderError(f"{type(exc).__name__}: {exc}") from None


def _parse_args(raw):
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}


class OpenAICompatibleProvider:
    """Any endpoint implementing POST {base}/chat/completions with `tools`."""
    name = "openai"
    live = True  # a real model decides the tool calls

    def __init__(self):
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.environ.get("OPENAI_MODEL", "")
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.timeout = float(os.environ.get("LLM_TIMEOUT", "120"))
        if not self.model:
            raise ProviderError("OPENAI_MODEL is not set")

    def chat(self, messages, tools):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        data = _post(f"{self.base}/chat/completions",
                     {"model": self.model, "messages": messages, "tools": tools, "temperature": 0},
                     headers, self.timeout)
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(f"unexpected response: {str(data)[:300]}") from None
        calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                  "arguments": _parse_args(c["function"].get("arguments"))}
                 for i, c in enumerate(msg.get("tool_calls") or [])]
        meta = {"response_id": data.get("id"), "served_model": data.get("model"), "usage": data.get("usage")}
        return {"content": msg.get("content") or "", "tool_calls": calls, "meta": meta}


class OllamaProvider:
    """Local Ollama via its native /api/chat endpoint (tool calling)."""
    name = "ollama"
    live = True

    def __init__(self):
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.model = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.timeout = float(os.environ.get("LLM_TIMEOUT", "300"))
        # Ollama's default 4096-token window silently drops the oldest messages (the request) when full
        self.num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))

    def chat(self, messages, tools):
        conv, names = [], {}
        for m in messages:  # OpenAI format -> Ollama format
            m = dict(m)
            if m.get("tool_calls"):
                names.update({c["id"]: c["function"]["name"] for c in m["tool_calls"]})
                m["tool_calls"] = [{"type": "function", "function": {
                    "name": c["function"]["name"], "arguments": _parse_args(c["function"]["arguments"])}}
                    for c in m["tool_calls"]]
            if m["role"] == "tool":  # Ollama identifies a tool result by tool_name
                m["tool_name"] = names.get(m.pop("tool_call_id", None), "")
            conv.append(m)
        data = _post(f"{self.host}/api/chat",
                     {"model": self.model, "messages": conv, "tools": tools, "stream": False,
                      "options": {"temperature": 0, "num_ctx": self.num_ctx}}, {}, self.timeout)
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise ProviderError(f"unexpected response: {str(data)[:300]}")
        turn = sum(m["role"] == "assistant" for m in messages)  # unique ids across turns
        calls = [{"id": f"ollama_{turn}_{i}", "name": c["function"]["name"],
                  "arguments": _parse_args(c["function"].get("arguments"))}
                 for i, c in enumerate(msg.get("tool_calls") or [])]
        meta = {"served_model": data.get("model"), "created_at": data.get("created_at"),
                "eval_count": data.get("eval_count")}
        return {"content": msg.get("content") or "", "tool_calls": calls, "meta": meta}


def make_provider(name=None):
    name = (name or os.environ.get("LLM_PROVIDER", "openai")).strip().lower()
    if name in ("openai", "openai_compatible"):
        return OpenAICompatibleProvider()
    if name == "ollama":
        return OllamaProvider()
    if name == "scripted":
        from .scripted import ScriptedProvider
        return ScriptedProvider()
    raise ProviderError(f"unknown LLM_PROVIDER '{name}' (use openai, ollama or scripted)")
