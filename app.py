import logging
from typing import Any

import hydra
import pandas as pd
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)


@hydra.main(config_path="config", config_name="config")
def my_app(cfg: DictConfig):

    print(OmegaConf.to_yaml(cfg))
    # Загружаем данные
    df = pd.read_csv("df.csv")
    X = df[cfg["dataset"]["columns"]]
    y = df[cfg["dataset"]["target"]]

    # Формируем трейн/тест
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    # Инстанцируем loss из отдельной группы; loss: null -> None
    loss = instantiate(
        OmegaConf.select(cfg, "loss", default=None),
        _execution_whitelist_=["src.loss.*"],
    )

    # Обучение модели (loss_function у CatBoost передаётся в конструктор)
    model_kwargs: dict[Any, Any] = {}
    # loss_function поддерживается только CatBoost — для остальных моделей падаем с понятной ошибкой
    if loss is not None:
        target = OmegaConf.select(cfg, "model._target_", default="")
        if "CatBoost" not in target:
            raise ValueError(
                f"loss={cfg['loss']['_target_']!r} не поддерживается моделью {target!r}. "
                + "Запустите с loss=null или используйте model=catboost."
            )
        model_kwargs["loss_function"] = loss
    model = instantiate(
        cfg["model"],
        _execution_whitelist_=["catboost.*", "lightgbm.*"],
        **model_kwargs,
    )
    model.fit(X_train, y_train)

    # Оценка
    y_pred = model.predict(X_test)
    mse = round(mean_squared_error(y_test, y_pred), 2)
    log.info(f"MSE: {mse}")


if __name__ == "__main__":
    my_app()
