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
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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
    """Графики результатов оценки на тестовой выборке (интерактивные, через report_plotly)."""
    logger = task.get_logger()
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
    logger.report_plotly(
        title="plots/actual_vs_predicted", series="samples", figure=scatter
    )

    # 2. Остатки против предсказаний
    resid_scatter = create_2d_scatter_series(
        np_row_wise=np.column_stack([y_plot_pred, residuals]),
        title="Residuals vs Predicted",
        series_name="samples",
        xtitle="Predicted",
        ytitle="Residual",
        mode="markers",
    )
    logger.report_plotly(
        title="plots/residuals_vs_pred", series="samples", figure=resid_scatter
    )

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
    logger.report_plotly(
        title="plots/line_actual_vs_pred", series="samples", figure=line
    )

    # 4. Таблица с примерами предсказаний
    df = pd.DataFrame(
        {
            "actual": y_true_arr[:20],
            "predicted": y_pred[:20],
            "residual": (y_true_arr - y_pred)[:20],
        }
    )
    logger.report_table(
        title="tables/sample_predictions", series="samples", table_plot=df
    )


def log_classification_report(
    task: Task,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    class_names: list[str] | None = None,
    prefix: str = "test",
) -> None:
    """Метрики и классификационный отчёт: скаляры, таблица и confusion matrix."""
    y_true_arr = np.asarray(y_true).flatten()
    y_pred_arr = np.asarray(y_pred).flatten()
    labels = sorted(np.unique(np.concatenate([y_true_arr, y_pred_arr])))
    names = class_names if class_names else [str(c) for c in labels]

    # 1. Скаляры с ключевыми метриками
    metrics = {
        "accuracy": accuracy_score(y_true_arr, y_pred_arr),
        "balanced_accuracy": balanced_accuracy_score(y_true_arr, y_pred_arr),
        "f1_macro": f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0),
        "f1_weighted": f1_score(
            y_true_arr, y_pred_arr, average="weighted", zero_division=0
        ),
        "precision_macro": precision_score(
            y_true_arr, y_pred_arr, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true_arr, y_pred_arr, average="macro", zero_division=0
        ),
    }
    # ROC AUC — только для бинарной задачи (или OvR для многоклассовой)
    if y_prob is not None and len(labels) == 2:
        y_prob_arr = np.asarray(y_prob).flatten()
        metrics["roc_auc"] = roc_auc_score(y_true_arr, y_prob_arr)
    elif y_prob is not None and len(labels) > 2:
        metrics["roc_auc_ovr"] = roc_auc_score(
            y_true_arr, np.asarray(y_prob), multi_class="ovr", average="macro"
        )

    for name, value in metrics.items():
        task.get_logger().report_single_value(
            name=f"{prefix}/{name}", value=float(value)
        )

    # 2. Полный classification_report как таблица
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).T.reset_index().rename(columns={"index": "class"})
    task.get_logger().report_table(
        title="tables/classification_report", series="classes", table_plot=report_df
    )

    # 3. Confusion matrix как таблица
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    cm_df = pd.DataFrame(cm, index=names, columns=[f"pred_{n}" for n in names])
    cm_df.index.name = "actual \\ predicted"
    task.get_logger().report_table(
        title="tables/confusion_matrix", series="matrix", table_plot=cm_df.reset_index()
    )

    log.info(
        "Классификационный отчёт залогирован: accuracy=%.4f, f1_macro=%.4f",
        metrics["accuracy"],
        metrics["f1_macro"],
    )
