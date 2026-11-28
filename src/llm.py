"""Pluggable LLM client so the pipeline runs with Ollama locally or Hugging Face
Transformers on a GPU host (e.g. Kaggle). Pick a backend with make_client()."""

from __future__ import annotations

import os
from typing import Optional


class LLMClient:
    def generate(self, prompt: str, system: Optional[str] = None,
                 temperature: float = 0.0, max_tokens: int = 1024) -> str:
        raise NotImplementedError


class OllamaClient(LLMClient):
    """Local Ollama. Needs the `ollama` package and a running daemon."""

    def __init__(self, model: str = "qwen2.5:7b"):
        import ollama  # noqa: F401  (imported lazily so the module loads without it)
        self.model = model
        self._ollama = ollama

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=1024):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = self._ollama.chat(
            model=self.model, messages=messages,
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        return resp["message"]["content"].strip()


class TransformersClient(LLMClient):
    """Hugging Face Transformers backend for a GPU host. Loads once and reuses."""

    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        self._torch = torch

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=1024):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        do_sample = temperature > 0
        with self._torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()


class EchoClient(LLMClient):
    """Deterministic stand-in for tests: returns a canned reply set on the instance."""

    def __init__(self, reply: str = "{}"):
        self.reply = reply

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=1024):
        return self.reply


class ScriptedClient(LLMClient):
    """Returns queued replies in order (for multi-step agent tests). Records the
    prompts it was given so tests can assert on them. Falls back to last reply."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self._i = 0

    def generate(self, prompt, system=None, temperature=0.0, max_tokens=1024):
        self.calls.append(prompt)
        if self._i < len(self.replies):
            r = self.replies[self._i]
            self._i += 1
            return r
        return self.replies[-1] if self.replies else ""


def make_client(backend: Optional[str] = None, model: Optional[str] = None) -> LLMClient:
    """backend: 'ollama' | 'transformers' | 'echo' (default from LLM_BACKEND env)."""
    backend = (backend or os.environ.get("LLM_BACKEND", "ollama")).lower()
    if backend == "ollama":
        return OllamaClient(model or "qwen2.5:7b")
    if backend == "transformers":
        return TransformersClient(model or "Qwen/Qwen2.5-1.5B-Instruct")
    if backend == "echo":
        return EchoClient(model or "{}")
    raise ValueError(f"unknown backend: {backend}")
