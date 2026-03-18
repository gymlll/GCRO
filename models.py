from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import json
import threading
import time

import requests


class BaseModel(ABC):
    """Abstract model interface with built-in concurrency guard."""

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        max_concurrency: int = 1,
        request_timeout: int = 120,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self._semaphore = threading.BoundedSemaphore(max(1, int(max_concurrency)))

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        pass

    @abstractmethod
    def generate_with_history(self, messages: List[Dict[str, str]], **kwargs) -> str:
        pass


class OllamaModel(BaseModel):
    """Ollama HTTP API wrapper."""

    def __init__(
        self,
        model_name: str = "llama3",
        host: str = "http://localhost:11434",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        max_concurrency: int = 1,
        request_timeout: int = 120,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        super().__init__(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            max_concurrency=max_concurrency,
            request_timeout=request_timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        self.host = host.rstrip("/")
        self.api_url = f"{self.host}/api/generate"
        self.chat_url = f"{self.host}/api/chat"

    def _check_connection(self) -> bool:
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def _post_with_retry(self, url: str, payload: Dict[str, Any]) -> requests.Response:
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                with self._semaphore:
                    resp = requests.post(url, json=payload, timeout=self.request_timeout)
                    resp.raise_for_status()
                    return resp
            except requests.RequestException as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_backoff ** attempt)

        raise RuntimeError(f"Ollama API call failed after retries: {last_err}")

    def generate(self, prompt: str, **kwargs) -> str:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        stream = kwargs.get("stream", False)

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if not self._check_connection():
            raise ConnectionError(f"Cannot connect to Ollama: {self.host}")

        response = self._post_with_retry(self.api_url, payload)

        if stream:
            full_response = ""
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        full_response += data.get("response", "")
                    except json.JSONDecodeError:
                        continue
            return full_response.strip()

        result = response.json()
        return result.get("response", "").strip()

    def generate_with_history(self, messages: List[Dict[str, str]], **kwargs) -> str:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        stream = kwargs.get("stream", False)

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if not self._check_connection():
            raise ConnectionError(f"Cannot connect to Ollama: {self.host}")

        response = self._post_with_retry(self.chat_url, payload)

        if stream:
            full_response = ""
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        if "message" in data:
                            full_response += data["message"].get("content", "")
                    except json.JSONDecodeError:
                        continue
            return full_response.strip()

        result = response.json()
        return result.get("message", {}).get("content", "").strip()


class OpenAIModel(BaseModel):
    """OpenAI-compatible chat completion wrapper."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        max_concurrency: int = 1,
        request_timeout: int = 120,
        max_retries: int = 3,
        retry_backoff: float = 1.5,
    ):
        super().__init__(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            max_concurrency=max_concurrency,
            request_timeout=request_timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        self.api_key = api_key
        self.base_url = base_url or "https://api.openai.com/v1"

        try:
            from openai import OpenAI

            self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=request_timeout)
        except ImportError:
            raise ImportError("OpenAIModel requires package `openai`. Install: pip install openai")

    def generate(self, prompt: str, **kwargs) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.generate_with_history(messages, **kwargs)

    def generate_with_history(self, messages: List[Dict[str, str]], **kwargs) -> str:
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                with self._semaphore:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                return (response.choices[0].message.content or "").strip()
            except Exception as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_backoff ** attempt)

        raise RuntimeError(f"OpenAI API call failed after retries: {last_err}")


def create_model(model_config: Dict[str, Any]) -> BaseModel:
    model_type = model_config.get("type", "").lower()

    common_kwargs = {
        "temperature": model_config.get("temperature", 0.7),
        "max_tokens": model_config.get("max_tokens", 2048),
        "max_concurrency": model_config.get("max_concurrency", 1),
        "request_timeout": model_config.get("request_timeout", 120),
        "max_retries": model_config.get("max_retries", 3),
        "retry_backoff": model_config.get("retry_backoff", 1.5),
    }

    if model_type == "ollama":
        return OllamaModel(
            model_name=model_config.get("model_name", "llama3"),
            host=model_config.get("host", "http://localhost:11434"),
            **common_kwargs,
        )

    if model_type == "openai":
        return OpenAIModel(
            api_key=model_config.get("api_key", ""),
            model_name=model_config.get("model_name", "gpt-4o-mini"),
            base_url=model_config.get("base_url"),
            **common_kwargs,
        )

    raise ValueError(f"Unsupported model type: {model_type}")
