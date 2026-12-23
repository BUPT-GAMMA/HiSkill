import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from openai import BadRequestError, OpenAI


class OpenAILLM:
    def __init__(
        self,
        api_key: str = "",
        api_base: str = "",
        model_name: str = "gpt-3.5-turbo",
        cache_path: str = "",
        flush_interval: int = 25,
        embedding_model_name: str = "",
        seed_cache_path: str = "",
        seed_cache_paths: Optional[List[str]] = None,
    ):
        key = api_key or os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
        base = api_base or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")
        if not key:
            raise ValueError("Missing OpenAI-compatible API key.")
        self.api_key = key
        self.api_base = (base.rstrip("/") if base else "https://api.openai.com/v1")
        self.client = OpenAI(api_key=key, base_url=base if base else None, timeout=120.0, max_retries=2)
        self.model_name = model_name
        embedding_key = (
            os.environ.get("SKILLGRAPH_EMBEDDING_KEY")
            or os.environ.get("OPENAI_EMBEDDING_KEY")
            or key
        )
        embedding_base = (
            os.environ.get("SKILLGRAPH_EMBEDDING_API_BASE")
            or os.environ.get("OPENAI_EMBEDDING_API_BASE")
            or self.api_base
        )
        self.embedding_api_key = embedding_key
        self.embedding_api_base = (embedding_base.rstrip("/") if embedding_base else self.api_base)
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        self.flush_interval = flush_interval
        self._pending_writes = 0
        self.soft_fail = os.environ.get("SKILLGRAPH_LLM_SOFT_FAIL", "1").lower() not in {"0", "false", "no"}
        self.fallback_model_name = (
            os.environ.get("SKILLGRAPH_FALLBACK_MODEL")
            or os.environ.get("OPENAI_FALLBACK_MODEL")
            or ""
        ).strip()
        self._warned_error_signatures = set()
        chat_seed_paths = []
        if seed_cache_path:
            chat_seed_paths.append(seed_cache_path)
        chat_seed_paths.extend(seed_cache_paths or [])
        for seed_path in chat_seed_paths:
            if seed_path and Path(seed_path).exists():
                try:
                    self.cache.update(json.load(open(seed_path, "r")))
                except Exception:
                    pass
        if self.cache_path and self.cache_path.exists():
            try:
                self.cache.update(json.load(open(self.cache_path, "r")))
            except Exception:
                pass

        self.embedding_model_name = self._normalize_embedding_model_name(
            embedding_model_name
            or os.environ.get("SKILLGRAPH_EMBEDDING_MODEL", "text-embedding-3-large")
        )
        self.embedding_client = bool(self.embedding_model_name)
        self.embedding_cache = {}

    @staticmethod
    def _normalize_embedding_model_name(model_name: str) -> str:
        return (model_name or "").strip()

    def _make_cache_key(self, messages: List[Dict], temperature: float, max_tokens: int) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        return hashlib.md5(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _make_embedding_cache_key(self, text: str) -> str:
        payload = {"model": self.embedding_model_name, "text": text}
        return hashlib.md5(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _warn_once(self, signature: str, message: str):
        if signature in self._warned_error_signatures:
            return
        self._warned_error_signatures.add(signature)
        print(message)

    def _request_chat(self, model_name: str, messages: List[Dict], temperature: float, max_tokens: int):
        response = self.client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    def chat(self, messages: List[Dict], temperature: float = 0.1, max_tokens: int = 512) -> str:
        cache_key = self._make_cache_key(messages, temperature, max_tokens)
        if cache_key in self.cache:
            return self.cache[cache_key]
        try:
            content = self._request_chat(self.model_name, messages, temperature, max_tokens)
        except BadRequestError as exc:
            error_text = str(exc)
            if (
                "thinking_level" in error_text
                or "thinking_config" in error_text
                or "Invalid value at 'request.generation_config" in error_text
            ):
                if self.fallback_model_name and self.fallback_model_name != self.model_name:
                    try:
                        self._warn_once(
                            f"fallback::{self.model_name}::{self.fallback_model_name}",
                            f"[OpenAILLM] Request rejected for model={self.model_name}; retrying with fallback model={self.fallback_model_name}.",
                        )
                        content = self._request_chat(self.fallback_model_name, messages, temperature, max_tokens)
                    except Exception as fallback_exc:
                        if not self.soft_fail:
                            raise fallback_exc
                        self._warn_once(
                            f"softfail::{self.model_name}",
                            f"[OpenAILLM] Request failed for model={self.model_name} and fallback={self.fallback_model_name}; returning empty response. Error: {fallback_exc}",
                        )
                        return ""
                else:
                    if not self.soft_fail:
                        raise
                    self._warn_once(
                        f"softfail::{self.model_name}",
                        f"[OpenAILLM] Request rejected for model={self.model_name}; returning empty response so caller can fall back. Error: {error_text}",
                    )
                    return ""
            else:
                if not self.soft_fail:
                    raise
                self._warn_once(
                    f"softfail::{self.model_name}::badrequest",
                    f"[OpenAILLM] BadRequest for model={self.model_name}; returning empty response. Error: {error_text}",
                )
                return ""
        except Exception as exc:
            if not self.soft_fail:
                raise
            self._warn_once(
                f"softfail::{self.model_name}::generic",
                f"[OpenAILLM] Request failed for model={self.model_name}; returning empty response. Error: {exc}",
            )
            return ""
        if self.cache_path:
            self.cache[cache_key] = content
            self._pending_writes += 1
            if self._pending_writes >= self.flush_interval:
                self.flush_cache()
        return content

    def has_embeddings(self) -> bool:
        return bool(self.embedding_client and self.embedding_model_name)

    def _request_embeddings(self, inputs: List[str]):
        payload = {
            "model": self.embedding_model_name,
            "input": inputs,
            "encoding_format": "float",
        }
        payload_path = ""
        config_path = ""
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as payload_file:
                json.dump(payload, payload_file, ensure_ascii=False)
                payload_path = payload_file.name
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as config_file:
                config_file.write(f'url = "{self.embedding_api_base}/embeddings"\n')
                config_file.write('request = "POST"\n')
                config_file.write(f'header = "Authorization: Bearer {self.embedding_api_key}"\n')
                config_file.write('header = "Content-Type: application/json"\n')
                config_file.write(f'data-binary = "@{payload_path}"\n')
                config_file.write("silent\n")
                config_file.write("show-error\n")
                config_file.write("fail-with-body\n")
                config_file.write("max-time = 120\n")
                config_path = config_file.name
            result = subprocess.run(
                ["curl", "--config", config_path],
                capture_output=True,
                text=True,
                timeout=150,
                check=False,
            )
            if result.returncode != 0:
                error_text = (result.stderr or result.stdout or "").strip()
                raise RuntimeError(f"curl embeddings request failed with exit {result.returncode}: {error_text[:1000]}")
            return json.loads(result.stdout)
        finally:
            for path in (payload_path, config_path):
                if path:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if not self.has_embeddings():
            return [[] for _ in texts]

        outputs: List[List[float] | None] = [None] * len(texts)
        uncached = []
        for index, raw_text in enumerate(texts):
            text = (raw_text or "").strip() or " "
            cache_key = self._make_embedding_cache_key(text)
            cached = self.embedding_cache.get(cache_key)
            if cached is not None:
                outputs[index] = [float(value) for value in cached]
            else:
                uncached.append((index, text, cache_key))

        if uncached:
            try:
                response = self._request_embeddings([item[1] for item in uncached])
                embedding_rows = response.get("data", []) if isinstance(response, dict) else []
                for payload, (_, _, cache_key) in zip(embedding_rows, uncached):
                    vector = [round(float(value), 6) for value in payload.get("embedding", [])]
                    self.embedding_cache[cache_key] = vector
                for index, _, cache_key in uncached:
                    outputs[index] = [float(value) for value in self.embedding_cache.get(cache_key, [])]
            except Exception as exc:
                if not self.soft_fail:
                    raise
                self._warn_once(
                    f"embedding_softfail::{self.embedding_model_name}",
                    f"[OpenAILLM] Embedding request failed for model={self.embedding_model_name}; falling back to sparse retrieval. Error: {exc}",
                )
                return [[] for _ in texts]

        return [vector or [] for vector in outputs]

    def flush_cache(self):
        if self.cache_path and self._pending_writes > 0:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "w") as file:
                json.dump(self.cache, file, ensure_ascii=False, indent=2)
            self._pending_writes = 0
