"""Логирование результатов в ClearML.

CatBoost поддерживается ClearML нативно (PatchCatBoostModelIO):
модель можно сохранить через model.save_model() — автохуки ClearML
регистрируют модель, а update_output_model загружает файл на сервер
и строит Model Evaluation (важность признаков и пр.).
"""

import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from clearml import Task
from clearml.utilities.plotly_reporter import (
    SeriesInfo,
    create_2d_scatter_series,
    create_line_plot,
    create_plotly_table,
)

log = logging.getLogger(__name__)

PROJECT_NAME = "HydraLearn"


def get_task(project_name: str = PROJECT_NAME, task_name: str | None = None) -> Task:
    """Инициализация ClearML-задачи (output_uri=True — обязательно для моделей)."""
    return Task.init(
        project_name=project_name,
        task_name=task_name,
        output_uri=True,
    )


def log_metrics(task: Task, metrics: dict[str, float], prefix: str = "test") -> None:
    """Скаляры со значениями качества на тестовой выборке."""
    for name, value in metrics.items():
        task.get_logger().report_single_value(name=f"{prefix}/{name}", value=value)


def log_model(task: Task, model, framework: str = "CatBoost") -> None:
    """Отправка обученной модели в ClearML."""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "model"
        model.save_model(str(model_path))

        # CatBoost сохраняет модель как каталог (model + model.json),
        # а ClearML скачивает по пути ОДИН файл.
        # Архивируем каталог в zip и загружаем его.
        zip_path = shutil.make_archive(
            base_name=str(model_path),
            format="zip",
            root_dir=tmpdir,
            base_dir=model_path.name,
        )

        model_url = task.update_output_model(
            model_path=zip_path,
            model_name=f"{framework} model",
            tags=[framework.lower()],
            auto_delete_file=False,  # не удалять zip сразу: он наш локальный файл
        )
    log.info("Модель загружена в ClearML: %s", model_url)


def log_evaluation_plots(
    task: Task,
    y_true: pd.Series,
    y_pred: np.ndarray,
    sample_limit: int = 1000,
) -> None:
    """Графики результатов оценки на тестовой выборке."""
    y_pred = np.asarray(y_pred, dtype=float).flatten()
    y_true_arr = np.asarray(y_true, dtype=float).flatten()

    # Ограничиваем число точек для интерактивных графиков
    if len(y_pred) > sample_limit:
        idx = np.random.default_rng(0).choice(len(y_pred), sample_limit, replace=False)
        y_plot, y_plot_pred = y_true_arr[idx], y_pred[idx]
    else:
        y_plot, y_plot_pred = y_true_arr, y_pred

    residuals = y_plot - y_plot_pred

    # 1. Scatter: факт vs прогноз
    scatter = create_2d_scatter_series(
        np_row_wise=np.column_stack([y_plot, y_plot_pred]),
        title="Test: Actual vs Predicted",
        series_name="samples",
        xtitle="Actual",
        ytitle="Predicted",
        mode="markers",
    )
    task.upload_artifact("plots/actual_vs_predicted", artifact_object=scatter)

    # 2. Остатки против предсказаний
    resid_scatter = create_2d_scatter_series(
        np_row_wise=np.column_stack([y_plot_pred, residuals]),
        title="Residuals vs Predicted",
        series_name="samples",
        xtitle="Predicted",
        ytitle="Residual",
        mode="markers",
    )
    task.upload_artifact("plots/residuals_vs_pred", artifact_object=resid_scatter)

    # 3. Line: первые N предсказаний против факта
    n_line = min(200, len(y_plot_pred))
    line = create_line_plot(
        title="Actual vs Predicted (first samples)",
        series=[
            SeriesInfo(
                "actual", np.column_stack([y_plot[:n_line], y_plot_pred[:n_line]])
            ),
        ],
        xtitle="test sample index",
        ytitle="target",
    )
    task.upload_artifact("plots/line_actual_vs_pred", artifact_object=line)

    # 4. Таблица с примерами предсказаний
    df = pd.DataFrame(
        {
            "actual": y_true_arr[:20],
            "predicted": y_pred[:20],
            "residual": (y_true_arr - y_pred)[:20],
        }
    )
    table = create_plotly_table(df, title="Sample predictions", series="samples")
    task.upload_artifact("tables/sample_predictions", artifact_object=table)
