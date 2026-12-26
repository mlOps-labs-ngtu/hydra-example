"""Скрипт генерации и загрузки датасета в ClearML.

Запуск:
    poetry run python scripts/upload_dataset.py
"""

import logging

from src.data import generate_dataset, upload_dataset

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def main() -> None:
    df = generate_dataset(n_samples=50_000, seed=42)
    dataset_id = upload_dataset(df, dataset_name="diabetes_large")
    log.info("Dataset id: %s", dataset_id)
    log.info("Используйте id в hydra-конфигах датасета: dataset_id: '%s'", dataset_id)
    print(dataset_id)


if __name__ == "__main__":
    main()

