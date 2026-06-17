from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    GEMINI_TOPIC_MODEL_NAME,
    GPT_TOPIC_LABELS,
    GPT_TOPIC_MODEL_NAME,
    GPT_TOPIC_TEXT_MAX_CHARS,
    LLM_TOPIC_REQUEST_DELAY_SECONDS,
    LLM_TOPIC_CACHE,
    NLP_ROOT,
    PROJECT_ROOT,
    TOPIC_TEXT_COLUMN,
)


SYSTEM_PROMPT = """
You classify Vietnamese financial news articles for a VN30 stock prediction pipeline.
Return only a compact JSON object that matches the requested schema.
Use the article text only; do not infer from future stock prices or outside data.
""".strip()


def _stable_topic_ids(labels: list[str]) -> dict[str, int]:
    return {label: index for index, label in enumerate(labels)}


TOPIC_ID_BY_LABEL = _stable_topic_ids(GPT_TOPIC_LABELS)


@dataclass
class GPTTopicConfig:
    provider: str = "openai"
    model_name: str = GPT_TOPIC_MODEL_NAME
    gemini_model_name: str = GEMINI_TOPIC_MODEL_NAME
    text_column: str = TOPIC_TEXT_COLUMN
    labels: list[str] | None = None
    cache_path: Path = LLM_TOPIC_CACHE
    max_chars: int = GPT_TOPIC_TEXT_MAX_CHARS
    retries: int = 6
    retry_sleep_seconds: float = 5.0
    request_delay_seconds: float = LLM_TOPIC_REQUEST_DELAY_SECONDS

    def resolved_labels(self) -> list[str]:
        return self.labels or GPT_TOPIC_LABELS


class LLMTopicClassifier:
    """
    LLM-based article-level topic assignment.

    It writes the downstream topic columns:
    topic_id, topic, topic_keywords, topic_label_readable.
    """

    def __init__(self, config: GPTTopicConfig | None = None) -> None:
        self.config = config or GPTTopicConfig()
        self.config.provider = self.config.provider.lower().strip()
        if self.config.provider not in {"openai", "gemini"}:
            raise ValueError("Topic provider must be either 'openai' or 'gemini'.")
        self.labels = self.config.resolved_labels()
        self.topic_id_by_label = _stable_topic_ids(self.labels)
        self._cache = self._load_cache(self.config.cache_path)
        self._client = None

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.config.text_column not in df.columns:
            raise ValueError(
                f"Input DataFrame must contain '{self.config.text_column}' for topic classification."
            )

        output = df.copy()
        labels: list[str] = []
        topics: list[str] = []
        topic_ids: list[int] = []
        keywords: list[list[str]] = []

        total = len(output)
        for position, (_, row) in enumerate(output.iterrows(), start=1):
            result = self._classify_row(row)
            label = self._normalize_label(result.get("topic_label_readable"))
            kw = self._normalize_keywords(result.get("topic_keywords"))

            labels.append(label)
            topics.append(label)
            topic_ids.append(self.topic_id_by_label[label])
            keywords.append(kw)

            if position == 1 or position % 50 == 0 or position == total:
                print(f"{self.config.provider} topic classification: {position}/{total}")

        output["topic_id"] = topic_ids
        output["topic"] = topics
        output["topic_keywords"] = keywords
        output["topic_label_readable"] = labels
        return output

    def _classify_row(self, row: pd.Series) -> dict[str, Any]:
        cache_key = self._cache_key(row)
        if cache_key in self._cache:
            return self._cache[cache_key]

        result = self._call_provider(row)
        self._cache[cache_key] = result
        self._append_cache(cache_key, result)
        if self.config.request_delay_seconds > 0:
            time.sleep(self.config.request_delay_seconds)
        return result

    def _call_provider(self, row: pd.Series) -> dict[str, Any]:
        prompt = self._build_user_prompt(row)

        last_error: Exception | None = None
        for attempt in range(1, self.config.retries + 1):
            try:
                if self.config.provider == "openai":
                    return self._openai_responses_api_call(self._get_openai_client(), prompt)
                return self._gemini_generate_content_call(prompt)
            except Exception as exc:
                last_error = exc
                if attempt >= self.config.retries:
                    break
                time.sleep(self._retry_sleep_seconds(exc, attempt))

        raise RuntimeError(
            f"{self.config.provider} topic classification failed after retries: {last_error}"
        ) from last_error

    def _retry_sleep_seconds(self, exc: Exception, attempt: int) -> float:
        response = getattr(exc, "response", None)
        retry_after = None
        if response is not None:
            retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), self.config.retry_sleep_seconds)
            except ValueError:
                pass
        return self.config.retry_sleep_seconds * (2 ** (attempt - 1))

    def _topic_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "topic_label_readable": {
                    "type": "string",
                    "enum": self.labels,
                },
                "topic_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 3,
                    "maxItems": 8,
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
            },
            "required": ["topic_label_readable", "topic_keywords", "confidence"],
        }

    def _openai_responses_api_call(self, client: Any, prompt: str) -> dict[str, Any]:
        schema = {
            **self._topic_schema(),
            "additionalProperties": False,
        }

        response = client.responses.create(
            model=self.config.model_name,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "vn_finance_topic",
                    "schema": schema,
                    "strict": True,
                }
            },
        )

        text = getattr(response, "output_text", None)
        if not text:
            text = self._extract_response_text(response)
        return json.loads(text)

    def _gemini_generate_content_call(self, prompt: str) -> dict[str, Any]:
        import requests

        api_key = self._load_api_key("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to Data_Mining_Final/.env as "
                "`GEMINI_API_KEY=your_api_key_here`, or set it in the terminal before running."
            )

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_model_name}:generateContent"
        )
        payload = {
            "systemInstruction": {
                "parts": [{"text": SYSTEM_PROMPT}],
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": self._gemini_schema(),
                "temperature": 0,
            },
        }
        response = requests.post(
            url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        text = self._extract_gemini_text(data)
        return json.loads(text)

    def _gemini_schema(self) -> dict[str, Any]:
        return {
            "type": "OBJECT",
            "properties": {
                "topic_label_readable": {
                    "type": "STRING",
                    "enum": self.labels,
                },
                "topic_keywords": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
                "confidence": {
                    "type": "NUMBER",
                },
            },
            "required": ["topic_label_readable", "topic_keywords", "confidence"],
        }

    def _get_openai_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_key = self._load_api_key("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to Data_Mining_Final/.env as "
                "`OPENAI_API_KEY=your_api_key_here`, or set it in the terminal before running."
            )

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The `openai` package is not installed. Run `pip install -r requirements.txt` "
                "after adding the dependency, or install `openai` in this environment."
            ) from exc

        self._client = OpenAI(api_key=api_key)
        if not hasattr(self._client, "responses"):
            raise RuntimeError(
                "The installed `openai` package does not expose the Responses API. "
                "Upgrade it with `pip install -U openai>=1.68.0`."
            )
        return self._client

    def _load_api_key(self, env_var: str) -> str | None:
        env_key = os.getenv(env_var)
        if env_key:
            return env_key.strip()

        for env_path in (PROJECT_ROOT / ".env", NLP_ROOT / ".env"):
            api_key = self._read_api_key_from_env_file(env_path, env_var)
            if api_key:
                os.environ[env_var] = api_key
                return api_key
        return None

    def _read_api_key_from_env_file(self, env_path: Path, env_var: str) -> str | None:
        if not env_path.exists():
            return None

        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            if key.strip() != env_var:
                continue
            return value.strip().strip('"').strip("'") or None
        return None

    def _build_user_prompt(self, row: pd.Series) -> str:
        title = str(row.get("title") or "").strip()
        source = str(row.get("source") or "").strip()
        tickers = row.get("related_tickers")
        text = str(row.get(self.config.text_column) or "").strip()
        text = text[: self.config.max_chars]

        return (
            "Classify this Vietnamese financial news article into exactly one topic label.\n"
            f"Allowed labels: {', '.join(self.labels)}\n\n"
            f"Source: {source}\n"
            f"Related tickers: {tickers}\n"
            f"Title: {title}\n"
            f"Article text: {text}\n\n"
            "Return JSON with topic_label_readable, topic_keywords, and confidence."
        )

    def _cache_key(self, row: pd.Series) -> str:
        article_id = str(row.get("article_id") or "").strip()
        model_key = self.config.model_name if self.config.provider == "openai" else self.config.gemini_model_name
        if article_id:
            return f"{self.config.provider}:{model_key}:{article_id}"
        text = str(row.get(self.config.text_column) or "")
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]
        return f"{self.config.provider}:{model_key}:{text_hash}"

    def _normalize_label(self, value: Any) -> str:
        label = str(value or "").strip()
        if label in self.topic_id_by_label:
            return label
        return "general_news" if "general_news" in self.topic_id_by_label else self.labels[-1]

    def _normalize_keywords(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        cleaned: list[str] = []
        for item in value:
            keyword = str(item).strip().lower()
            if keyword and keyword not in cleaned:
                cleaned.append(keyword)
        return cleaned[:8]

    def _load_cache(self, path: Path) -> dict[str, dict[str, Any]]:
        if not path.exists():
            return {}

        cache: dict[str, dict[str, Any]] = {}
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    cache[str(row["cache_key"])] = row["result"]
                except (KeyError, json.JSONDecodeError):
                    continue
        return cache

    def _append_cache(self, cache_key: str, result: dict[str, Any]) -> None:
        self.config.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"cache_key": cache_key, "result": result}
        with self.config.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _extract_response_text(self, response: Any) -> str:
        data = response.model_dump() if hasattr(response, "model_dump") else response
        for item in data.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in {"output_text", "text"} and content.get("text"):
                    return content["text"]
        raise RuntimeError("OpenAI response did not contain output text.")

    def _extract_gemini_text(self, response: dict[str, Any]) -> str:
        candidates = response.get("candidates") or []
        for candidate in candidates:
            parts = candidate.get("content", {}).get("parts", [])
            for part in parts:
                text = part.get("text")
                if text:
                    return text
        raise RuntimeError(f"Gemini response did not contain text: {response}")


GPTTopicClassifier = LLMTopicClassifier


def print_topic_summary(df: pd.DataFrame) -> None:
    print("\nTopic Summary")
    print("-------------")
    print(f"Shape: {df.shape}")

    if "topic_id" in df.columns:
        print(f"Unique topic_ids: {df['topic_id'].nunique()}")

    if "topic" in df.columns:
        print(f"Unique topics   : {df['topic'].nunique()}")

    if "topic_id" in df.columns:
        print("\nTopic frequency:")
        print(df["topic_id"].value_counts(dropna=False).head(10))

    if "topic_label_readable" in df.columns:
        print("\nReadable topic labels:")
        print(df["topic_label_readable"].value_counts(dropna=False).head(10))

    preview_cols = ["title", "topic_id", "topic", "topic_label_readable", "topic_keywords", "keywords"]
    existing_cols = [column for column in preview_cols if column in df.columns]
    print("\nPreview topics")
    print("--------------")
    print(df[existing_cols].head(10))
