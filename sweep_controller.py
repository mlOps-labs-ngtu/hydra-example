import hydra
from clearml import Task
from clearml.automation import HyperParameterOptimizer
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="config", config_name="sweep")
def run_sweep(cfg: DictConfig) -> None:
    task = Task.init(
        project_name=cfg.project_name,
        task_name=f"Sweep: {cfg.sweep.name}",
        task_type=Task.TaskTypes.optimizer,
        reuse_last_task_id=False,
    )

    # _convert_="all" переводит OmegaConf ListConfig в обычные Python list
    hyper_parameters = [
        instantiate(param_cfg, _convert_="all")
        for param_cfg in cfg.sweep.hyper_parameters
    ]
    optimizer_cls = get_class(cfg.sweep.optimizer_class)

    optimizer = HyperParameterOptimizer(
        base_task_id=cfg.base_task_id,
        hyper_parameters=hyper_parameters,
        objective_metric_title=cfg.objective.title,
        objective_metric_series=cfg.objective.series,
        objective_metric_sign=cfg.objective.sign,
        optimizer_class=optimizer_cls,
        execution_queue=cfg.execution_queue,
        spawn_project=cfg.spawn_project,
        max_number_of_concurrent_tasks=cfg.max_concurrent,
        total_max_jobs=cfg.sweep.get("total_max_jobs", None),
        time_limit_per_job=cfg.sweep.get("time_limit_per_job", None),
        pool_period_min=cfg.sweep.get("pool_period_min", 0.5),
        # Отключаем дублирующую секцию opt, чтобы Hydra была единственным конфигом
        auto_connect_task=False,
    )

    optimizer.start()
    optimizer.wait()
    optimizer.stop()
    task.close()


if __name__ == "__main__":
    run_sweep()
