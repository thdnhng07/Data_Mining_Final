from pathlib import Path
import pandas as pd
import pyarrow.dataset as ds

from .schema import (
    aggregate_article_tickers,
    standardize_articles_schema,
    standardize_article_tickers_schema,
    validate_joined_articles,
)


def load_one_parquet(path: str | Path) -> pd.DataFrame:
    """
    Load a single parquet file into a pandas DataFrame.

    Args:
        path: Path to a .parquet file

    Returns:
        pd.DataFrame
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".parquet":
        raise ValueError(f"Expected a .parquet file, got: {path.name}")

    df = pd.read_parquet(path)
    return df


def load_all_parquets(folder: str | Path) -> pd.DataFrame:
    """
    Load all parquet files in a folder and concatenate them.

    Args:
        folder: Folder containing .parquet files

    Returns:
        pd.DataFrame
    """
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"Expected a folder, got: {folder}")

    parquet_files = sorted(folder.glob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in: {folder}")

    dfs = []
    for file_path in parquet_files:
        df = pd.read_parquet(file_path)
        dfs.append(df)

    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df


def load_partitioned_parquet_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load a parquet dataset stored as a partitioned directory.

    This is intended for scraper outputs such as:
    - data/output/articles/
    - data/output/article_tickers/
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if path.is_file():
        return pd.read_parquet(path)

    try:
        dataset = ds.dataset(path, format="parquet", partitioning="hive")
        table = dataset.to_table()
        return table.to_pandas()
    except Exception:
        parquet_files = sorted(path.rglob("*.parquet"))

        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found under dataset path: {path}")

        dfs = [pd.read_parquet(file_path) for file_path in parquet_files]
        return pd.concat(dfs, ignore_index=True)


def load_articles_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load and standardize the scraper article dataset.
    """
    df = load_partitioned_parquet_dataset(path)
    return standardize_articles_schema(df)


def load_article_tickers_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load and standardize the scraper article_tickers dataset.
    """
    df = load_partitioned_parquet_dataset(path)
    return standardize_article_tickers_schema(df)


def join_articles_with_tickers(
    articles_df: pd.DataFrame,
    article_tickers_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join article rows with ticker mappings and produce one row per article.

    Output schema keeps:
    - one row per article_id
    - related_tickers as list[str]
    """
    articles_df = standardize_articles_schema(articles_df)
    article_tickers_df = standardize_article_tickers_schema(article_tickers_df)

    ticker_lists = aggregate_article_tickers(article_tickers_df)

    joined = articles_df.merge(
        ticker_lists,
        on="article_id",
        how="left",
        suffixes=("", "_from_mapping"),
    )

    if "related_tickers_from_mapping" in joined.columns:
        joined["related_tickers"] = joined["related_tickers_from_mapping"].combine_first(
            joined["related_tickers"]
        )
        joined = joined.drop(columns=["related_tickers_from_mapping"])

    joined["related_tickers"] = joined["related_tickers"].apply(
        lambda value: value if isinstance(value, list) else []
    )

    joined = joined.drop_duplicates(subset=["article_id"]).reset_index(drop=True)
    validate_joined_articles(joined)

    return joined


def print_basic_info(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """
    Print basic information for quick debugging.

    Args:
        df: Input DataFrame
        name: Name to display
    """
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(df.head())
