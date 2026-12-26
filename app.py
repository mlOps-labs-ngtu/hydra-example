import logging
from typing import Any

import hydra
from clearml import Task
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.clearml_logging import (
    PROJECT_NAME,
    get_task,
    log_evaluation_plots,
    log_metrics,
    log_model,
)
from src.data import load_dataset_from_clearml

log = logging.getLogger(__name__)


@hydra.main(config_path="config", config_name="config")
def my_app(cfg: DictConfig):

    print(OmegaConf.to_yaml(cfg))

    # Инициализация ClearML Task (проект HydraLearn)
    # ClearML автоматически патчит Hydra через PatchHydra при импорте
    task: Task = get_task(project_name=PROJECT_NAME)

    # Загружаем данные из ClearML Dataset по id из hydra-конфига
    df = load_dataset_from_clearml(
        dataset_id=cfg["dataset"]["dataset_id"],
    )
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

    # Fit-параметры из hydra-конфига (опционально, группа fit)
    fit_node = OmegaConf.select(cfg, "fit", default=None)
    fit_params: dict[Any, Any] = {}
    if fit_node is not None:
        converted = OmegaConf.to_container(fit_node, resolve=True)
        if isinstance(converted, dict):
            fit_params = converted
    model.fit(X_train, y_train, **fit_params)

    # Оценка
    y_pred = model.predict(X_test)
    mse = round(float(mean_squared_error(y_test, y_pred)), 2)
    r2 = round(float(r2_score(y_test, y_pred)), 4)
    log.info(f"MSE: {mse}, R2: {r2}")

    # Скаляры со значениями качества
    log_metrics(task, {"mse": mse, "rmse": mse**0.5, "r2": r2})

    # Модель и графики в ClearML (CatBoost поддерживается нативно)
    framework = (
        "CatBoost"
        if "CatBoost" in OmegaConf.select(cfg, "model._target_", default="")
        else "LightGBM"
    )
    log_model(task, model, framework=framework)
    log_evaluation_plots(task, y_test, y_pred)

    task.flush()
    task.mark_completed()


if __name__ == "__main__":
    my_app()
