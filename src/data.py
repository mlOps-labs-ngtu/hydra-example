"""Генерация синтетического датасета и загрузка его в ClearML Dataset."""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from clearml import Dataset

from src.clearml_logging import PROJECT_NAME

log = logging.getLogger(__name__)

COLUMNS = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
TARGET = "target"


def generate_dataset(n_samples: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """Аналог sklearn.load_diabetes, но большего объёма."""
    rng = np.random.default_rng(seed)

    # Коррелированные признаки, как в diabetes
    corr = np.full((len(COLUMNS), len(COLUMNS)), 0.3)
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    X = rng.standard_normal((n_samples, len(COLUMNS))) @ L.T

    # Целевая переменная (шкала как у diabetes: ~25..346)
    weights = np.array([0.5, -0.1, 0.45, 0.2, 0.15, 0.25, -0.1, 0.3, 0.2, 0.1])
    y = (X @ weights) * 40.0 + 150.0 + rng.standard_normal(n_samples) * 20.0

    df = pd.DataFrame(X, columns=COLUMNS)
    df[TARGET] = y
    return df


def upload_dataset(df: pd.DataFrame, dataset_name: str = "diabetes_large") -> str:
    """Загружает датасет в ClearML, возвращает его dataset id."""
    ds = Dataset.create(
        dataset_project=PROJECT_NAME,
        dataset_name=dataset_name,
    )
    # Важно: файл должен существовать на момент upload(), поэтому
    # пишем CSV в постоянную временную директорию и удаляем после finalize
    data_dir = Path(tempfile.mkdtemp(prefix="clearml_ds_"))
    csv_path = data_dir / f"{dataset_name}.csv"
    df.to_csv(csv_path, index=False)
    ds.add_files(path=str(csv_path))
    assert ds.list_added_files(), "add_files не добавил файлы"

    ds.upload()
    ds.finalize()
    csv_path.unlink(missing_ok=True)
    data_dir.rmdir()
    log.info("Датасет загружен: %s", ds.id)
    return ds.id


def load_dataset_from_clearml(dataset_id: str) -> pd.DataFrame:
    """Загружает датасет из ClearML по id в DataFrame."""
    ds = Dataset.get(dataset_id=dataset_id, dataset_project=PROJECT_NAME)
    local_path = ds.get_local_copy()
    csv_files = list(Path(local_path).rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"CSV не найден в датасете {dataset_id} ({local_path})")
    df = pd.read_csv(csv_files[0])
    log.info("Датасет %s загружен локально в %s", dataset_id, local_path)
    return df

