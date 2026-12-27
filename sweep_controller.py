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

    # _convert_="all" превращает ListConfig из OmegaConf в обычные Python list,
    # чтобы ClearML корректно сериализовал пространство поиска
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
        max_number_of_concurrent_tasks=cfg.max_concurrent,
        # Ключевой флаг: отключаем дублирующую секцию opt, чтобы Hydra была
        # единственным источником конфигурации контроллера
        auto_connect_task=False,
    )

    # start_locally() — контроллер и дочерние задачи запускаются локально;
    # start() — контроллер ставит дочерние задачи в execution_queue для агентов
    optimizer.start()
    optimizer.wait()
    optimizer.stop()
    task.close()


if __name__ == "__main__":
    run_sweep()
