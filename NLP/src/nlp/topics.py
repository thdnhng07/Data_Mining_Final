from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

from .config import (
    TOPIC_EMBEDDING_MODEL_NAME,
    TOPIC_LABEL_WORDS,
    TOPIC_LANGUAGE,
    TOPIC_MIN_DF,
    TOPIC_MIN_TOPIC_SIZE,
    TOPIC_MODEL_DIR,
    TOPIC_NGRAM_MAX,
    TOPIC_NGRAM_MIN,
    TOPIC_REDUCE_OUTLIERS,
    TOPIC_TEXT_COLUMN,
    TOPIC_TOP_N_WORDS,
)
from .preprocess import TOPIC_STOPWORDS


TOPIC_THEME_KEYWORDS: dict[str, set[str]] = {
    "banking_finance": {
        "ngân", "hàng", "tài", "tiền", "lãi", "lãi suất", "nợ", "vay", "vốn", "tín", "thẻ",
        "chứng", "khoán", "cổ", "phiếu", "đầu tư", "doanh thu", "lợi nhuận",
    },
    "real_estate": {
        "bất", "động", "sản", "dự", "án", "khu", "đô", "thị", "nhà", "đất", "vinhomes",
        "chung cư", "phân khu", "mặt bằng",
    },
    "energy_commodities": {
        "xăng", "dầu", "điện", "vàng", "khí", "than", "năng", "lượng", "giá xăng",
        "xăng dầu", "nhiên liệu",
    },
    "health_lifestyle": {
        "ung", "thư", "bệnh", "sức", "khỏe", "cơ", "thể", "ăn", "uống", "dinh dưỡng",
        "thực phẩm", "mệt", "mỏi",
    },
    "education_labor": {
        "học", "trường", "sinh", "viên", "giáo", "lao", "động", "việc", "nghề", "đào",
        "đào tạo", "tuyển sinh",
    },
    "technology_ai": {
        "ai", "công nghệ", "chip", "phần mềm", "robot", "musk", "elon", "trí tuệ",
        "nhân tạo", "startup",
    },
    "transport_weather": {
        "giao", "thông", "mưa", "đường", "xe", "bão", "dông", "ngập", "nút", "phân luồng",
    },
    "business_consumer": {
        "doanh", "nghiệp", "bán", "hàng", "thị", "trường", "sản", "phẩm", "đối", "tác",
        "thương hiệu", "tiêu dùng", "khách hàng",
    },
}


def bertopic_dependencies_available() -> tuple[bool, list[str]]:
    missing: list[str] = []

    try:
        import bertopic  # noqa: F401
    except ImportError:
        missing.append("bertopic")

    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        missing.append("sentence-transformers")

    try:
        import umap  # noqa: F401
    except ImportError:
        missing.append("umap-learn")

    try:
        import hdbscan  # noqa: F401
    except ImportError:
        missing.append("hdbscan")

    return len(missing) == 0, missing


@dataclass
class BERTopicConfig:
    text_column: str = TOPIC_TEXT_COLUMN
    embedding_model_name: str = TOPIC_EMBEDDING_MODEL_NAME
    language: str = TOPIC_LANGUAGE
    min_topic_size: int = TOPIC_MIN_TOPIC_SIZE
    top_n_words: int = TOPIC_TOP_N_WORDS
    ngram_min: int = TOPIC_NGRAM_MIN
    ngram_max: int = TOPIC_NGRAM_MAX
    min_df: int = TOPIC_MIN_DF
    reduce_outliers: bool = TOPIC_REDUCE_OUTLIERS
    label_words: int = TOPIC_LABEL_WORDS
    model_dir: Path = TOPIC_MODEL_DIR


class BERTopicModeler:
    """
    Optional BERTopic stage for article-level topic assignment.

    This wrapper keeps the current sentiment pipeline stable:
    - when BERTopic dependencies are unavailable, the topic stage can remain off
    - when enabled, a clear error explains what is missing
    """

    def __init__(self, config: BERTopicConfig | None = None) -> None:
        self.config = config or BERTopicConfig()
        self.model = None
        self.embedding_model = None

    def _ensure_dependencies(self) -> None:
        available, missing = bertopic_dependencies_available()
        if available:
            return

        missing_str = ", ".join(missing)
        raise RuntimeError(
            "BERTopic dependencies are not available. "
            f"Missing packages: {missing_str}. "
            "Keep the topic stage disabled, or install those packages in the project environment "
            "before running with --enable-topics."
        )

    def _build_model(self):
        self._ensure_dependencies()

        from bertopic import BERTopic
        from bertopic.representation import KeyBERTInspired
        from sklearn.feature_extraction.text import CountVectorizer
        from sentence_transformers import SentenceTransformer
        from umap import UMAP

        self.embedding_model = SentenceTransformer(self.config.embedding_model_name)
        vectorizer_model = CountVectorizer(
            ngram_range=(self.config.ngram_min, self.config.ngram_max),
            min_df=self.config.min_df,
            stop_words=list(TOPIC_STOPWORDS),
        )
        # n_jobs=1 prevents OpenMP thread conflicts that cause segfaults on macOS
        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=42,
            n_jobs=1,
            low_memory=True,
        )
        return BERTopic(
            embedding_model=self.embedding_model,
            umap_model=umap_model,
            vectorizer_model=vectorizer_model,
            representation_model=KeyBERTInspired(),
            language=self.config.language,
            min_topic_size=self.config.min_topic_size,
            top_n_words=self.config.top_n_words,
            calculate_probabilities=False,
            verbose=True,
        )

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.config.text_column not in df.columns:
            raise ValueError(
                f"Input DataFrame must contain '{self.config.text_column}' for topic modeling."
            )

        texts = df[self.config.text_column].fillna("").astype(str).tolist()
        if not texts:
            raise ValueError("BERTopic stage received an empty dataset.")

        if self.model is None:
            self.model = self._build_model()

        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        topics, _probabilities = self.model.fit_transform(texts, embeddings)

        if self.config.reduce_outliers and any(topic_id == -1 for topic_id in topics):
            try:
                reduced_topics = self.model.reduce_outliers(
                    texts,
                    topics,
                    embeddings=embeddings,
                    strategy="embeddings",
                )
                if reduced_topics is not None:
                    topics = reduced_topics
                    self.model.update_topics(texts, topics=topics)
            except Exception as exc:
                logger.warning("BERTopic outlier reduction failed; keeping raw topics: %s", exc)

        topic_keywords_map = self._build_topic_keywords_map(topics)
        topic_names = self._build_topic_name_map(topic_keywords_map)
        topic_readable_map = self._build_readable_label_map(topic_keywords_map)

        df_topics = df.copy()
        df_topics["topic_id"] = topics
        df_topics["topic"] = [topic_names.get(topic_id, f"topic_{topic_id}") for topic_id in topics]
        df_topics["topic_keywords"] = [
            topic_keywords_map.get(topic_id, []) for topic_id in topics
        ]
        df_topics["topic_label_readable"] = [
            topic_readable_map.get(topic_id, "general_news") for topic_id in topics
        ]
        return df_topics

    def _build_topic_keywords_map(self, topics: list[int]) -> dict[int, list[str]]:
        topic_keywords: dict[int, list[str]] = {}
        for topic_id in sorted(set(topics)):
            words = self._extract_topic_words(topic_id)
            topic_keywords[topic_id] = words
        return topic_keywords

    def _build_topic_name_map(self, topic_keywords_map: dict[int, list[str]]) -> dict[int, str]:
        topic_names: dict[int, str] = {}

        for topic_id, words in topic_keywords_map.items():
            if not words:
                topic_names[topic_id] = f"topic_{topic_id}"
                continue
            label = "_".join(words[: self.config.label_words])
            topic_names[topic_id] = f"{topic_id}_{label}"

        return topic_names

    def _build_readable_label_map(self, topic_keywords_map: dict[int, list[str]]) -> dict[int, str]:
        readable_map: dict[int, str] = {}
        for topic_id, words in topic_keywords_map.items():
            readable_map[topic_id] = infer_readable_topic_label(words)
        return readable_map

    def _extract_topic_words(self, topic_id: int) -> list[str]:
        topic_terms = self.model.get_topic(topic_id)
        if not topic_terms:
            return []

        cleaned_words: list[str] = []
        for word, _score in topic_terms:
            normalized = str(word).strip().lower()
            if not normalized:
                continue
            if normalized in TOPIC_STOPWORDS:
                continue
            if len(normalized) <= 2:
                continue
            if normalized.isdigit():
                continue
            if normalized not in cleaned_words:
                cleaned_words.append(normalized)

        return cleaned_words

    def save_model(self) -> Path:
        if self.model is None:
            raise RuntimeError("No BERTopic model is loaded or trained yet.")

        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self.model.save(str(self.config.model_dir))
        return self.config.model_dir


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


def infer_readable_topic_label(words: list[str]) -> str:
    if not words:
        return "general_news"

    scores: dict[str, int] = {}
    word_set = set(words)

    for label, keywords in TOPIC_THEME_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword in word_set:
                score += 2
                continue
            if any(keyword in word or word in keyword for word in words):
                score += 1
        scores[label] = score

    best_label = max(scores, key=scores.get)
    if scores[best_label] <= 0:
        return "general_news"
    return best_label
