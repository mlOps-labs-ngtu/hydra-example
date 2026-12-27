# Работа с `hydra-core` и ClearML OSS: конспект и база для инструкции

Этот документ объединяет ключевые механики интеграции **Hydra** и **ClearML OSS**: от базового переопределения параметров в CLI и Web UI до запуска массовых экспериментов (Multirun / HPO) и решения частых инфраструктурных проблем.

---

## 1. Как Hydra работает вместе с ClearML OSS

ClearML поддерживает `hydra-core` автоматически (через механизм `PatchHydra` при импорте). Когда `Task.init()` вызывается внутри функции с декоратором `@hydra.main`, ClearML сам перехватывает собранный конфиг `OmegaConf` и все CLI-переопределения.

После запуска в Web UI на вкладке **CONFIGURATION** появляются две секции:
1. **CONFIGURATION OBJECTS → OmegaConf** — итоговый собранный YAML-конфиг запуска.
2. **HYPERPARAMETERS → Hydra** — переопределения параметров (overrides) и служебный флаг `_allow_omegaconf_edit_`.

### Обязательные правила написания кода (`main.py`)
* **Вызывайте `Task.init()` внутри `@hydra.main`**, а не на уровне модуля (иначе при серии запусков всё сольётся в одну задачу).
* **Инициализируйте `Task` до `print(OmegaConf.to_yaml(cfg))`**, чтобы вывод попал во вкладку **CONSOLE**.
* **Передавайте `reuse_last_task_id=False`** в `Task.init()`, чтобы каждый новый запуск (особенно в multirun) создавал отдельную задачу.
* **Завершайте задачу через `task.close()`, а не `task.mark_completed()`**. Вызов `mark_completed()` принудительно завершает Python-процесс, что ломает локальный multirun и может не дать фоновым потокам сбросить последние метрики.

```python
import hydra
from omegaconf import DictConfig, OmegaConf
from clearml import Task


@hydra.main(version_base=None, config_path="config", config_name="config")
def my_app(cfg: DictConfig) -> None:
    task = Task.init(
        project_name="HydraLearn",
        task_name="experiment",
        reuse_last_task_id=False,
    )
    print(OmegaConf.to_yaml(cfg))

    # ... загрузка данных, обучение модели через hydra.utils.instantiate(cfg.model), логирование ...

    task.flush()
    task.close()


if __name__ == "__main__":
    my_app()
```

---

## 2. Как переопределять параметры при запуске

### Вариант А: Через командную строку (CLI)

Работает стандартный синтаксис Hydra — ClearML автоматически сохранит переданные изменения в секцию **HYPERPARAMETERS → Hydra**:

* **Переключение группы конфигов (Config Group):**
  ```bash
  python main.py model=lightgbm dataset=ds1 loss=null
  ```
* **Переопределение вложенного параметра (dot-нотация):**
  ```bash
  python main.py model=catboost model.learning_rate=0.01 model.max_depth=6
  ```
* **Добавление нового ключа (`+`) и удаление существующего (`~`):**
  ```bash
  python main.py +model.l2_leaf_reg=3.0 ~model.devices
  ```

### Вариант Б: Через Web UI ClearML (Clone → Edit → Enqueue)

Чтобы перезапустить эксперимент с другими параметрами на удалённом `clearml-agent` без правки кода:
1. Найдите базовую задачу в проекте и нажмите **Clone** (задача перейдёт в статус **Draft**).
2. Откройте вкладку **CONFIGURATION**.

В ClearML предусмотрены **два режима редактирования Hydra-конфига**, которыми управляет флаг `_allow_omegaconf_edit_` в секции **HYPERPARAMETERS → Hydra**:

| Режим | Значение `_allow_omegaconf_edit_` | Где и как редактировать в UI | Когда использовать |
| :--- | :--- | :--- | :--- |
| **Через overrides (рекомендуемый)** | `False` *(по умолчанию)* | **HYPERPARAMETERS → Hydra** → нажать **Edit** → добавить/изменить строки в dot-нотации (например, `model` = `lightgbm`, `model.learning_rate` = `0.03`) | Основной способ: сохраняет интерполяции `${...}`, корректно переключает группы конфигов (`model`, `dataset`, `loss`) и обязателен для HPO |
| **Прямая правка YAML** | `True` | **CONFIGURATION OBJECTS → OmegaConf** → нажать **Edit** → отредактировать итоговый YAML целиком | Когда нужно вручную переписать крупный вложенный блок или список (например, сетку параметров) |

3. После сохранения правок нажмите правой кнопкой по задаче → **Enqueue** → выберите нужную очередь (например, `gpu`, `cpu` или `default`).

*Проверка:* после запуска на агенте во вкладке **CONFIGURATION → OmegaConf** появится пересобранный конфиг уже с новыми значениями.

---

## 3. Массовые запуски (Multirun и HPO)

### Локальный Hydra Multirun (`-m`)
Подходит для быстрого перебора прямо на машине студента (при условии, что в коде стоит `reuse_last_task_id=False` и `task.close()`):

```bash
python main.py -m model=catboost,lightgbm model.learning_rate=0.01,0.05 model.max_depth=6,9
```
Каждая комбинация создаст отдельную задачу в ClearML.

> **Важное ограничение ClearML OSS:** флаг `-m` / `--multirun` нельзя включить напрямую из Web UI для удалённого запуска на `clearml-agent`, так как одна задача ClearML соответствует одному запуску. Встроенное графическое HPO-приложение доступно только в коммерческом ClearML Pro.

### Аналог Multirun в ClearML OSS: контроллер `HyperParameterOptimizer` + Hydra

Для запуска переборов на агентах с управлением из UI используется отдельная задача-контроллер на базе `HyperParameterOptimizer` (поддерживает `GridSearch` и `OptimizerOptuna`). Её также удобно конфигурировать через Hydra.

#### 1. Структура конфигов контроллера
В папку `config/` добавляются точка входа `sweep.yaml` и папка `sweep/` с пресетами:

**`config/sweep.yaml`:**
```yaml
defaults:
  - sweep: all_models
  - _self_

project_name: HydraLearn
spawn_project: "${project_name}/sweeps/${sweep.name}"
base_task_id: "PASTE_BASE_TASK_ID"
execution_queue: "gpu"
max_concurrent: 1

objective:
  title: "metrics"   # должно совпадать с вкладкой SCALARS базовой задачи
  series: "rmse"
  sign: "min"
```

**Пресет для `GridSearch` (`config/sweep/all_models.yaml`):**
```yaml
name: "CatBoost & LightGBM Grid"
optimizer_class: clearml.automation.GridSearch

hyper_parameters:
  - _target_: clearml.automation.DiscreteParameterRange
    name: Hydra/model
    values: [catboost, lightgbm]
  - _target_: clearml.automation.DiscreteParameterRange
    name: Hydra/model.learning_rate
    values: [0.01, 0.05, 0.1]
  - _target_: clearml.automation.DiscreteParameterRange
    name: Hydra/model.max_depth
    values: [6, 9]
```

**Пресет для `Optuna` (`config/sweep/optuna.yaml`):**
> Требует `pip install optuna` в окружении контроллера. Для Optuna **обязательно** задавать `total_max_jobs`, иначе перебор не остановится сам. В `LogUniformParameterRange` указываются **показатели степени** (`base ** min_value .. base ** max_value`).

```yaml
name: "CatBoost & LightGBM Optuna"
optimizer_class: clearml.automation.optuna.OptimizerOptuna
total_max_jobs: 20
time_limit_per_job: 15.0
pool_period_min: 0.25

hyper_parameters:
  - _target_: clearml.automation.DiscreteParameterRange
    name: Hydra/model
    values: [catboost, lightgbm]
  - _target_: clearml.automation.LogUniformParameterRange
    name: Hydra/model.learning_rate
    min_value: -3.0    # 10^-3 = 0.001
    max_value: -0.5    # 10^-0.5 ≈ 0.316
    base: 10
  - _target_: clearml.automation.UniformIntegerParameterRange
    name: Hydra/model.n_estimators
    min_value: 100
    max_value: 800
    step_size: 50
  - _target_: clearml.automation.UniformIntegerParameterRange
    name: Hydra/model.max_depth
    min_value: 4
    max_value: 10
    step_size: 1
```

#### 2. Код контроллера (`sweep_controller.py`)
```python
import hydra
from hydra.utils import get_class, instantiate
from omegaconf import DictConfig
from clearml import Task
from clearml.automation import HyperParameterOptimizer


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
```

* **Запуск из CLI:** `python sweep_controller.py sweep=optuna execution_queue=gpu`
* **Запуск из UI:** клонируете контроллер → меняете `sweep`, `base_task_id` или `execution_queue` в **HYPERPARAMETERS → Hydra** (при `_allow_omegaconf_edit_: False`) или правите сетку целиком в **OmegaConf** (при `True`) → отправляете контроллер в очередь `services`.
* **Важно про GPU:** на одной видеокарте держите `max_concurrent: 1`, чтобы параллельные задачи (например, CatBoost на GPU) не конкурировали за VRAM.

---

## 4. Организация задач и борьба с «мусором» в таблице

В таблице задач ClearML OSS нет сворачиваемого дерева «родитель → потомки» (список внутри проекта всегда плоский). Порядок поддерживают следующими способами:

1. **Подпроекты (лучший способ для HPO):** используйте слэш `/` в имени проекта через `spawn_project: "HydraLearn/sweeps/${sweep.name}"`. Контроллер остаётся в корне `HydraLearn`, а все дочерние прогоны складываются во вложенную папку.
2. **Автоархивация худших запусков:** параметр `save_top_k_tasks_only=5` в `HyperParameterOptimizer` оставляет активными только топ-5 задач, отправляя остальные в архив.
3. **Фильтры в Web UI:**
   * Фильтр по колонке **TYPE** (`optimizer`) — показывает только контроллеры.
   * Двойной клик по тегу в фильтре **TAGS** ставит крестик `X` (исключение тега).
4. **Скрытые задачи:** системный тег `hidden` (`task.set_system_tags(...)`) полностью убирает задачу из таблицы (увидеть их можно через **Settings → User Preferences → Show Hidden Projects**).

---

## 5. Шпаргалка по очередям, агентам и частым проблемам

### Смена очереди при запуске
* **В Web UI:** Clone → Enqueue → выбрать очередь в списке **Queue**.
* **В HPO-контроллере:** через Hydra CLI `python sweep_controller.py execution_queue=gpu` или в UI в секции `Hydra`.
* **В коде обычного скрипта (отправка самого себя на агент):**
  ```python
  task.execute_remotely(queue_name="gpu", clone=False)
  ```

### Нужен ли сервисный агент (`services`), если уже есть GPU-агент?
* Для **обычного обучения** (`main.py`) — **нет**, хватает GPU-агента.
* Для **HPO-контроллера, запускаемого локально** с ПК — **нет** (контроллер работает локально, дочерние задачи уходят на GPU-агент).
* Для **HPO-контроллера, запускаемого из Web UI (Enqueue)** — **да**, нужен отдельный лёгкий CPU/services-агент на очередь `services`. Если отправить контроллер в ту же очередь, где работает единственный GPU-агент, возникнет **deadlock**: агент займёт слот контроллером и не сможет взять в работу его дочерние задачи.

Запуск отдельного агента для очереди `services`:
```bash
# Вариант с Docker (несколько контроллеров параллельно):
clearml-agent daemon --services-mode --detached --queue services --create-queue --docker python:3.11-slim --cpu-only

# Вариант без Docker (1 контроллер за раз):
clearml-agent daemon --cpu-only --detached --queue services --create-queue
```

### Почему нет графиков загрузки CPU/RAM/GPU (`:monitor:machine`, `:monitor:gpu`)?
По умолчанию `ResourceMonitor` отправляет первую точку и ждёт старта итераций **30 секунд**. Быстрое обучение завершается раньше, чем монитор успеет отправить данные.

**Решение:** уменьшить интервалы в `Task.init()` (не ставить `0`, иначе сбросится на дефолт 30 сек) и закрывать задачу через `task.close()`:
```python
task = Task.init(
    project_name="HydraLearn",
    auto_resource_monitoring={
        "sample_frequency_per_sec": 2.0,
        "report_frequency_sec": 2.0,
        "first_report_sec": 1.0,
        "wait_for_first_iteration_to_start_sec": 1.0,
        "max_wait_for_first_iteration_to_start_sec": 1.0,
    },
)
```
Если в UI всё ещё не видно точек на коротком запуске — переключите ось X во вкладке **SCALARS** на **Relative Time** или **Wall Time**. Если нет только GPU-метрик, проверьте наличие `nvidia-ml-py` / `pynvml` в окружении задачи.

### Локально Git по SSH, а на агенте доступ только по HTTPS (с PAT)
`clearml-agent` умеет сам переписывать `git@host:org/repo.git` в `https://...`, сохраняя коммит и локальные незакоммиченные правки. На стороне агента задайте переменные окружения (или пропишите аналогичные поля в секции `agent` файла `~/clearml.conf`):

```bash
export CLEARML_AGENT_GIT_USER="ваш_логин" # для GitLab часто "oauth2"
export CLEARML_AGENT_GIT_PASS="ваш_PAT"
export CLEARML_AGENT_GIT_HOST="github.com" # опционально, ограничивает домен
export CLEARML_AGENT__AGENT__FORCE_GIT_SSH_PROTOCOL=false
```

*Проверка на агенте:* `clearml-agent config | grep -i git`.
*Альтернативы (если нет доступа к агенту):* `git config --global url."https://github.com/".insteadOf "git@github.com:"` на хосте агента (для публичных репо), `task.set_repo(...)` в коде или ручная правка поля **REPOSITORY** во вкладке **EXECUTION → SOURCE CODE** в статусе Draft.