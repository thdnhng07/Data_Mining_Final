from __future__ import annotations

from typing import Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import (
    PHOBERT_BATCH_SIZE,
    PHOBERT_DEVICE,
    PHOBERT_MAX_LENGTH,
    SENTIMENT_LABELS,
)


class DummySentimentClassifier:
    """
    A simple rule-based sentiment classifier for testing the NLP pipeline.

    Output format is designed to stay compatible with a future PhoBERT classifier:
        predict_one(text) -> (score, label)

    score: float in [-1, 1]
    label: one of {"negative", "neutral", "positive"}
    """

    def __init__(self) -> None:
        self.positive_keywords = [
            "tăng",
            "tăng trưởng",
            "lãi",
            "lợi nhuận",
            "khởi sắc",
            "tích cực",
            "bứt phá",
            "mở rộng",
            "cải thiện",
            "phục hồi",
            "động lực",
            "vượt kế hoạch",
            "thu hút",
            "tăng mạnh",
            "dẫn đầu",
        ]

        self.negative_keywords = [
            "giảm",
            "lỗ",
            "thua lỗ",
            "suy giảm",
            "áp lực",
            "rủi ro",
            "khó khăn",
            "ảm đạm",
            "thu hẹp",
            "đình trệ",
            "gánh nặng",
            "sụt giảm",
            "nợ xấu",
            "biến động",
            "lao dốc",
        ]

    def predict_one(self, text: str) -> Tuple[float, str]:
        """
        Predict sentiment for one text.

        Rule:
        - count positive and negative keyword hits
        - convert to score in [-1, 1]
        """
        if not text or not str(text).strip():
            return 0.0, "neutral"

        text_lower = str(text).lower()

        pos_hits = sum(kw in text_lower for kw in self.positive_keywords)
        neg_hits = sum(kw in text_lower for kw in self.negative_keywords)

        total_hits = pos_hits + neg_hits

        if total_hits == 0:
            return 0.0, "neutral"

        score = (pos_hits - neg_hits) / total_hits

        if score > 0:
            label = "positive"
        elif score < 0:
            label = "negative"
        else:
            label = "neutral"

        return float(score), label

    def predict_with_metadata(self, text: str) -> dict[str, float | str]:
        score, label = self.predict_one(text)
        signal = label.capitalize()
        confidence = 1.0 if label != "neutral" else 0.5
        return {
            "score": score,
            "label": label,
            "signal": signal,
            "confidence": confidence,
        }


class PhoBertSentimentClassifier:
    """
    PhoBERT sentiment classifier for Vietnamese news.

    Keeps the old interface:
        predict_one(text) -> (score, label)

    And adds richer metadata used by the new design:
        predict_with_metadata(text) -> {
            "score": float,
            "label": str,
            "signal": str,
            "confidence": float,
        }
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = PHOBERT_MAX_LENGTH,
        batch_size: int = PHOBERT_BATCH_SIZE,
        device: str = PHOBERT_DEVICE,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = self._resolve_device(device)
        print(f"PhoBERT device: {self.device} (requested: {device})")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        if int(getattr(self.model.config, "num_labels", 0)) != 3:
            raise ValueError(
                f"PhoBERT sentiment model must have 3 labels, "
                f"but got num_labels={self.model.config.num_labels} "
                f"for model {model_name!r}."
            )

        self.id2label = getattr(self.model.config, "id2label", {}) or {}
        self.label2id = getattr(self.model.config, "label2id", {}) or {}
        self.normalized_id2label = self._build_normalized_id2label()

    def _resolve_device(self, requested_device: str) -> str:
        if requested_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _normalize_label_name(self, label_name: str) -> str:
        normalized = str(label_name).strip().lower()

        mapping = {
            "neg": "negative",
            "negative": "negative",
            "label_0": "negative",
            "0": "negative",
            "neu": "neutral",
            "neutral": "neutral",
            "label_1": "neutral",
            "1": "neutral",
            "pos": "positive",
            "positive": "positive",
            "label_2": "positive",
            "2": "positive",
        }

        return mapping.get(normalized, normalized)

    def _build_normalized_id2label(self) -> dict[int, str]:
        if self.id2label:
            normalized = {
                int(label_id): self._normalize_label_name(label_name)
                for label_id, label_name in self.id2label.items()
            }
            return normalized

        return {index: label for index, label in enumerate(SENTIMENT_LABELS)}

    def _split_long_text(self, text: str) -> list[str]:
        text = str(text).strip()
        if not text:
            return [""]

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )
        input_ids = encoded["input_ids"]

        if len(input_ids) <= self.max_length:
            return [text]

        chunks: list[str] = []
        for start in range(0, len(input_ids), self.max_length):
            chunk_ids = input_ids[start:start + self.max_length]
            chunk_text = self.tokenizer.decode(chunk_ids, skip_special_tokens=True)
            chunk_text = str(chunk_text).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks or [text[:2000]]

    def _predict_probs(self, text: str) -> list[float]:
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).detach().cpu().tolist()

        return [float(prob) for prob in probs]

    def _predict_probs_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1).detach().cpu().tolist()

        return [[float(prob) for prob in row] for row in probs]

    def _aggregate_chunk_predictions(self, chunk_probs_list: list[list[float]]) -> dict[str, float | str]:
        if not chunk_probs_list:
            return {
                "score": 0.0,
                "label": "neutral",
                "signal": "Neutral",
                "confidence": 0.0,
            }

        weighted_sum = [0.0] * len(chunk_probs_list[0])
        total_weight = 0.0

        for probs in chunk_probs_list:
            confidence = max(probs)
            total_weight += confidence
            for index, prob in enumerate(probs):
                weighted_sum[index] += prob * confidence

        if total_weight == 0:
            averaged_probs = [1 / len(weighted_sum)] * len(weighted_sum)
        else:
            averaged_probs = [value / total_weight for value in weighted_sum]

        best_index = int(max(range(len(averaged_probs)), key=lambda idx: averaged_probs[idx]))
        label = self.normalized_id2label.get(best_index, "neutral")
        confidence = float(max(averaged_probs))

        negative_index = None
        positive_index = None

        for index, label_name in self.normalized_id2label.items():
            if label_name == "negative":
                negative_index = index
            elif label_name == "positive":
                positive_index = index

        negative_prob = averaged_probs[negative_index] if negative_index is not None else 0.0
        positive_prob = averaged_probs[positive_index] if positive_index is not None else 0.0
        score = float(positive_prob - negative_prob)

        return {
            "score": score,
            "label": label,
            "signal": label.capitalize(),
            "confidence": confidence,
        }

    def predict_one(self, text: str) -> Tuple[float, str]:
        result = self.predict_with_metadata(text)
        return float(result["score"]), str(result["label"])

    def predict_with_metadata(self, text: str) -> dict[str, float | str]:
        if not text or not str(text).strip():
            return {
                "score": 0.0,
                "label": "neutral",
                "signal": "Neutral",
                "confidence": 0.0,
            }

        chunks = self._split_long_text(text)
        chunk_probs_list = [self._predict_probs(chunk) for chunk in chunks]
        return self._aggregate_chunk_predictions(chunk_probs_list)

    def predict_batch(self, texts: list[str]) -> list[dict[str, float | str]]:
        """
        Predict sentiment for many articles using batched PhoBERT inference.

        Steps:
        1. Split each article into 0..n chunks
        2. Flatten all chunks across the batch
        3. Run chunk inference in mini-batches
        4. Re-group chunk probabilities back to each article
        5. Aggregate each article by confidence-weighted chunk average
        """
        if not texts:
            return []

        article_chunks: list[list[str]] = []
        flat_chunks: list[str] = []

        for text in texts:
            if not text or not str(text).strip():
                article_chunks.append([])
                continue

            chunks = self._split_long_text(text)
            article_chunks.append(chunks)
            flat_chunks.extend(chunks)

        flat_chunk_probs: list[list[float]] = []
        total_batches = (len(flat_chunks) + self.batch_size - 1) // self.batch_size
        for start in tqdm(range(0, len(flat_chunks), self.batch_size), total=total_batches, desc="Sentiment"):
            batch_texts = flat_chunks[start:start + self.batch_size]
            flat_chunk_probs.extend(self._predict_probs_batch(batch_texts))

        results: list[dict[str, float | str]] = []
        cursor = 0

        for chunks in article_chunks:
            if not chunks:
                results.append({
                    "score": 0.0,
                    "label": "neutral",
                    "signal": "Neutral",
                    "confidence": 0.0,
                })
                continue

            chunk_probs_list = flat_chunk_probs[cursor:cursor + len(chunks)]
            cursor += len(chunks)
            results.append(self._aggregate_chunk_predictions(chunk_probs_list))

        return results
