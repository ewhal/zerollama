"""Execute held-out SLEEP probes without training or changing model references.

HTTP runs require an explicit lab port. HF dependencies are imported only when
an HF runner is constructed, so scoring and HTTP evaluation need only stdlib.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
import shlex
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from training_sleep import adapter_digest
from training_sleep_eval import fingerprint, score_answers


def validate_limits(max_tokens: int, context_length: int, seed: int) -> None:
    if not 1 <= max_tokens <= 512 or not 64 <= context_length <= 8192:
        raise ValueError("max_tokens must be 1..512 and context_length 64..8192")
    if not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be 0..4294967295")


class ProbeTruncated(ValueError):
    """A bounded generation exhausted its output budget, not an input/API error."""
    def __init__(self, response):
        super().__init__("probe hit generation limit; increase max_tokens")
        self.response = response


def evaluation_settings(max_tokens, context_length, seed):
    return {"max_tokens": max_tokens, "context_length": context_length,
            "seed": seed, "temperature": 0, "think": False,
            "decoding_policy": "greedy_v1", "prompt_policy": "budget_guidance_v1", "repeat_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0}


def evaluation_prompt(prompt):
    # Match api.OutputBudgetGuidance explicitly on both backends. All lab output
    # budgets (<=512) are below its 12288-token threshold. Go insertion is idempotent.
    guidance = "Keep the reply concise; the remaining output budget is tight."
    if guidance in prompt:
        return prompt
    return prompt.rstrip(" \t\r\n") + "\n\n" + guidance


def greedy_generation_config(model, tokenizer, max_tokens):
    from transformers import GenerationConfig
    # Retain vocabulary-specific boundaries, not model-authored sampling,
    # beam-search, suppression, repetition, or minimum-length defaults.
    previous = model.generation_config
    return GenerationConfig(do_sample=False, num_beams=1, num_return_sequences=1,
        repetition_penalty=1.0, max_new_tokens=max_tokens,
        bos_token_id=previous.bos_token_id, eos_token_id=previous.eos_token_id,
        pad_token_id=tokenizer.eos_token_id)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("evaluation endpoint redirects are not allowed")


def lab_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
        or parsed.port is None or parsed.port in (11434, 8081)
        or parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path not in ("", "/")):
        raise ValueError("use an http(s) origin with an explicit lab port (not 11434/8081)")
    return endpoint.rstrip("/")


def served_gguf_identity(show: dict) -> dict:
    """Read the CAS blob name, not a filesystem path supplied by the caller."""
    sources = []
    adapters = False
    for line in show.get("modelfile", "").splitlines():
        if not re.match(r"^(FROM|ADAPTER)\s", line):
            continue
        parts = shlex.split(line)
        if parts[0] == "ADAPTER":
            adapters = True
        elif len(parts) == 2:
            name = parts[1].replace("\\", "/").rsplit("/", 1)[-1]
            match = re.fullmatch(r"sha256[-:]([a-f0-9]{64})", name)
            sources.append(match.group(1) if match else None)
    standalone = len(sources) == 1 and sources[0] is not None and not adapters
    return {"gguf_digest": sources[0] if standalone else None,
            "standalone_gguf": standalone,
            "serve_config_hash": fingerprint({key: show.get(key) for key in
                ("modelfile", "template", "system", "parameters", "messages", "renderer", "parser")})}


class HTTPRunner:
    def __init__(self, endpoint: str, model: str, *, max_tokens=128,
                 context_length=2048, seed=0, timeout=120):
        validate_limits(max_tokens, context_length, seed)
        if not math.isfinite(timeout) or not 0 < timeout <= 600:
            raise ValueError("timeout must be finite and 0..600 seconds")
        self.endpoint = lab_endpoint(endpoint)
        self.model = model
        self.settings = evaluation_settings(max_tokens, context_length, seed)
        self.timeout = timeout
        self.opener = build_opener(NoRedirect())

    def request(self, path: str, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.endpoint + path, data=data,
                          headers={"Content-Type": "application/json"})
        with self.opener.open(request, timeout=self.timeout) as response:
            raw = response.read(4 * 1024 * 1024 + 1)
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("evaluation response exceeds 4 MiB")
        result = json.loads(raw)
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError(f"evaluation request failed: {result}")
        return result

    def identity(self):
        models = self.request("/api/tags").get("models", [])
        matches = [m for m in models if m.get("name") == self.model]
        if len(matches) != 1 or not re.fullmatch(r"(?:sha256:)?[a-f0-9]{64}", matches[0].get("digest", "")):
            raise ValueError("model must be an exact local /api/tags name with a SHA256 digest")
        if matches[0].get("remote_host") or matches[0].get("remote_model"):
            raise ValueError("remote/cloud model tags are not supported by this local retention lab")
        show = self.request("/api/show", {"model": self.model})
        if show.get("remote_host") or show.get("remote_model"):
            raise ValueError("remote/cloud model tags are not supported")
        return {"backend": "ollama_http", "model": self.model,
                "model_digest": matches[0]["digest"], "endpoint": self.endpoint,
                **served_gguf_identity(show)}

    def predict(self, prompt: str):
        response = self.request("/api/chat", {
            "model": self.model, "messages": [{"role": "user", "content": evaluation_prompt(prompt)}],
            "stream": False, "think": False,
            "options": {"temperature": 0, "seed": self.settings["seed"],
                        "num_predict": self.settings["max_tokens"],
                        "num_ctx": self.settings["context_length"],
                        "repeat_penalty": 1.0, "repeat_last_n": 0,
                        "presence_penalty": 0.0, "frequency_penalty": 0.0,
                        "top_k": 1, "top_p": 1.0, "min_p": 0.0, "mirostat": 0},
        })
        if response.get("model") != self.model or response.get("done") is not True:
            raise ValueError("generation did not finish on the requested model")
        if response.get("prompt_truncated") is True:
            raise ValueError("probe input was truncated; increase the evaluation budget")
        message = response.get("message", {})
        answer = message.get("content")
        if not isinstance(answer, str) or message.get("tool_calls"):
            raise ValueError("probe requires a text answer, not tool calls")
        if response.get("done_reason") == "length":
            raise ProbeTruncated(answer)
        return answer

    def close(self):
        pass  # Do not unload or otherwise change a user's lab server.


class HFRunner:
    def __init__(self, model: str, revision: str, *, adapter=None, device="cpu",
                 max_tokens=128, context_length=2048, seed=0, precision="auto"):
        validate_limits(max_tokens, context_length, seed)
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("HF evaluation requires a pinned 40-character revision")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", model):
            raise ValueError("model must be a Hugging Face owner/repository")
        if device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda, or mps")
        if precision not in ("auto", "float32", "bfloat16"):
            raise ValueError("precision must be auto, float32, or bfloat16")
        self.precision = ("bfloat16" if device == "cuda" else "float32") if precision == "auto" else precision
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

        self.torch, self.device = torch, device
        self.adapter = adapter
        self.model_name, self.revision = model, revision
        self.settings = evaluation_settings(max_tokens, context_length, seed)
        self.initial_adapter_digest = adapter_digest(adapter) if adapter else None
        set_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(
            adapter or model, **({} if adapter else {"revision": revision}), trust_remote_code=False)
        if not self.tokenizer.chat_template:
            raise ValueError("HF evaluation requires the model's explicit chat template")
        dtype = getattr(torch, self.precision)
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision,
                                                        torch_dtype=dtype, trust_remote_code=False)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=False)
        self.model.to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        # Replacing the model default also prevents newer generate() versions
        # from filling unset values from the original generation_config.json.
        self.model.generation_config = greedy_generation_config(self.model, self.tokenizer, max_tokens)

    def identity(self):
        digest = adapter_digest(self.adapter) if self.adapter else None
        if digest != self.initial_adapter_digest:
            raise ValueError("adapter changed during evaluation")
        identity = {"backend": "hf", "model": self.model_name, "revision": self.revision,
                    "adapter_digest": digest, "device": self.device,
                    "precision": self.precision,
                    "template_hash": fingerprint(self.tokenizer.chat_template)}
        identity["model_digest"] = fingerprint({k: v for k, v in identity.items() if k != "device"})
        return identity

    def predict(self, prompt: str):
        return self.predict_messages([{"role": "user", "content": evaluation_prompt(prompt)}])

    def predict_messages(self, messages):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        length = encoded["input_ids"].shape[-1]
        if length + self.settings["max_tokens"] > self.settings["context_length"]:
            raise ValueError("probe exceeds context budget; truncation is disabled")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, do_sample=False,
                                         max_new_tokens=self.settings["max_tokens"],
                                         pad_token_id=self.tokenizer.eos_token_id)
        tokens = output[0][length:]
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if len(tokens) >= self.settings["max_tokens"] and int(tokens[-1]) not in eos:
            raise ProbeTruncated(self.tokenizer.decode(tokens, skip_special_tokens=True))
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def close(self):
        self.model = None
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            self.torch.mps.empty_cache()


def evaluate(items: list[dict], runner, *, record_truncations=False) -> dict:
    # Validate coverage before any network or model work. Do not pass expected
    # answers, source material, earlier responses, or conversation state to predict.
    if not 1 <= len(items) <= 10000:
        raise ValueError("evaluation requires 1..10000 probes")
    score_answers(items, {item["id"]: "" for item in items})
    for item in items:
        if not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
            raise ValueError("each probe needs a nonempty prompt")
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()
    if record_truncations and any(not item["answer"].strip().rstrip(".").strip() for item in items):
        raise ValueError("recording truncations requires nonempty reference answers")
    answers, durations, failures = {}, {}, {}
    identity = runner.identity()
    for item in items:
        probe_start = time.monotonic()
        try:
            answer = runner.predict(item["prompt"])
        except ProbeTruncated as exc:
            if not record_truncations:
                raise ValueError(f"probe {item['id']}: {exc}") from exc
            answer = ""
            failures[item["id"]] = {"kind": "generation_limit", "response": exc.response}
        except ValueError as exc:
            raise ValueError(f"probe {item['id']}: {exc}") from exc
        if not isinstance(answer, str):
            raise ValueError("runner returned a non-text answer")
        answers[item["id"]] = answer
        durations[item["id"]] = time.monotonic() - probe_start
    if runner.identity() != identity:
        raise ValueError("model identity changed during evaluation; discard this run")
    report = score_answers(items, answers)
    report.update({"model_digest": identity["model_digest"], "identity": identity,
                   "execution": {"started_at": started, "wall_seconds": time.monotonic() - t0,
                                 "probe_seconds": durations, "settings": dict(runner.settings,
                                     truncation_policy="record_failure" if record_truncations else "reject"),
                                 "context": "single_user_message_without_sources"},
                   "answers": answers, "probe_failures": failures})
    return report
