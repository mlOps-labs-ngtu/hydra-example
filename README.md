# HydraLearn

Учебный ML-проект, связывающий:

- **Hydra** — композиция конфигов и переопределение параметров из CLI / ClearML UI;
- **ClearML OSS** — трекинг параметров, метрик, артефактов и запуск задач через очереди;
- **Poetry** — управление зависимостями;
- **CatBoost / LightGBM** — обучение регрессоров на датасете из ClearML Dataset.

CatBoost не использует GPU, поэтому достаточно обычных CPU-очередей (`default`, `cpu`).

---

## Быстрый запуск

### Установка зависимостей

```bash
poetry install
```

### Конфигурация ClearML

Конфиг ClearML по умолчанию лежит в `~/clearml.conf` и создаётся интерактивно:

```bash
clearml-init
```

Мастер спросит адрес ClearML server (webserver), файлы логов и credentials. После этого все команды из инструкции работают без дополнительных переменных окружения.

Если по умолчанию стоит несколько профилей, переключение выполняется так:

```bash
clearml-get-context                        # список доступных профилей
clearml-get-context --switch <profile>     # переключить активный профиль
```

Либо использовать отдельный конфиг-файл и указывать его через переменную окружения:

```bash
clearml-init --file ./my-clearml.conf
export CLEARML_CONFIG_FILE=./my-clearml.conf
```

Переменная `CLEARML_CONFIG_FILE` действует до конца сессии shell. Если не задавать её, ClearML использует `~/clearml.conf`.

> Конфиг содержит credentials — не коммитьте его в git. Файл `lenow-clearml.conf` в репозитории уже добавлен в `.gitignore`.

### Загрузка датасета

Скрипт генерирует синтетический датасет (аналог sklearn diabetes, 50 000 строк) и загружает его в ClearML Dataset:

```bash
poetry run python scripts/upload_dataset.py
```

Скрипт выведет `dataset_id`. Укажите его в конфиге датасета, например в `config/dataset/ds1.yaml`:

```yaml
dataset_id: "<dataset_id_from_upload>"
columns: [age, bp, s1, s2, s5, s6]
target: target
```

### Запуск обучения

```bash
poetry run python app.py
```

По умолчанию применяется `config/config.yaml`:

```yaml
defaults:
  - dataset: ds1
  - loss: null
  - model: catboost
  - _self_
```

---

## Параметры запуска (Hydra overrides)

### Выбор конфига из группы

```bash
# модель LightGBM вместо CatBoost
poetry run python app.py model=lgbm

# другой датасет
poetry run python app.py dataset=ds2

# отключить loss (включён по умолчанию только если задан явно)
poetry run python app.py loss=null
```

### Изменение вложенных параметров

```bash
# параметр модели
poetry run python app.py model.learning_rate=0.01

# добавить новый ключ
poetry run python app.py +model.some_new_param=1

# удалить ключ
poetry run python app.py ~model.some_old_param
```

### Пример полного набора параметров

```bash
poetry run python app.py \
  model=catboost \
  dataset=ds1 \
  model.learning_rate=0.01 \
  model.n_estimators=300 \
  model.max_depth=6
```

### Loss

Доступны два пресета: `loss=logloss` и `loss=rmse`. Custom loss передаётся в CatBoost через `loss_function`, поэтому поддерживается только для `model=catboost`; для LightGBM используйте `loss=null` (иначе `app.py` завершится с `ValueError`).

```bash
poetry run python app.py model=catboost loss=rmse
```

### Локальный multirun

```bash
poetry run python app.py -m \
  model=catboost,lgbm \
  model.learning_rate=0.01,0.05 \
  model.max_depth=6,9
```

Каждая комбинация параметров создаёт отдельную ClearML Task.

---

## Запуск и настройка параметров через ClearML UI

ClearML автоматически интегрируется с Hydra через `PatchHydra`. После запуска в UI доступны две секции:

- **CONFIGURATION OBJECTS → OmegaConf** — итоговый YAML-конфиг запуска. Удобен для просмотра; при прямой правке теряются интерполяции `${...}` и композиция Hydra.
- **HYPERPARAMETERS → Hydra** — overrides в синтаксисе Hydra CLI. Рекомендованный способ правки через UI; обязателен для HPO.

Порядок перезапуска задачи с другими параметрами:

1. Найти задачу в проекте → **Clone** (задача переходит в статус Draft).
2. Открыть **CONFIGURATION** и изменить параметры через **HYPERPARAMETERS → Hydra**:

   ```text
   model=lgbm
   dataset=ds1
   loss=null
   model.learning_rate=0.03
   model.n_estimators=200
   model.max_depth=7
   ```

3. Правый клик по задаче → **Enqueue** → выбрать очередь (например, `default`).

Подробный конспект по интеграции Hydra и ClearML OSS: [`hydra_clearml_oss.md`](./hydra_clearml_oss.md).

---

## Массовые запуски: HyperParameterOptimizer

`sweep_controller.py` запускает ClearML `HyperParameterOptimizer` (Grid Search или Optuna) по Hydra-конфигам. Пресеты перебора лежат в `config/sweep/`, базовый конфиг — `config/sweep.yaml`.

### Подготовка: base_task_id

Перед запуском укажите в `config/sweep.yaml` ID базовой задачи, полученной при запуске `app.py`:

```yaml
base_task_id: "PASTE_BASE_TASK_ID" # заменить на реальный task id из ClearML UI
```

### Grid Search

```bash
poetry run python sweep_controller.py \
  sweep=all_models \
  execution_queue=default
```

Сетка параметров — в `config/sweep/all_models.yaml` (перебор завершается по исчерпанию сетки).

### Optuna

```bash
poetry run python sweep_controller.py \
  sweep=optuna \
  execution_queue=default
```

Для Optuna обязательно задавать `total_max_jobs`, иначе перебор не остановится сам (в `config/sweep/optuna.yaml` он равен 20). Требует `poetry add optuna --group dev` (или основного окружения) в окружении контроллера.

### Очередь

Очередь переопределяется через `execution_queue=<queue>`:

```bash
poetry run python sweep_controller.py execution_queue=cpu
```

Очередь `services` предназначена для service-агентов, исполняющих задачи-контроллеры, и не рекомендуется для обычного обучения — см. `hydra_clearml_oss.md`, раздел про deadlock контроллера и агента.

---

## Структура проекта

```text
.
├── app.py                     # основной entrypoint обучения
├── sweep_controller.py        # запуск ClearML HyperParameterOptimizer через Hydra
├── lenow-clearml.conf         # локальный ClearML config (в .gitignore)
├── pyproject.toml             # Poetry-проект и зависимости
├── hydra_clearml_oss.md       # конспект по Hydra + ClearML OSS
├── config/
│   ├── config.yaml            # основной Hydra config
│   ├── sweep.yaml             # базовый config sweep-контроллера
│   ├── dataset/               # ds1.yaml, ds2.yaml: dataset_id, columns, target
│   ├── model/                 # catboost.yaml, lgbm.yaml: параметры моделей
│   ├── loss/                  # logloss.yaml, rmse.yaml: custom objective
│   └── sweep/                 # all_models.yaml (grid), optuna.yaml
├── src/
│   ├── clearml_logging.py     # Task init, метрики, модели, plots
│   ├── data.py                # генерация и загрузка ClearML datasets
│   └── loss.py                # классы custom objectives
└── scripts/
    └── upload_dataset.py      # генерация и загрузка датасета в ClearML
```

---

## Как работает `hydra.utils.instantiate`

Ключевая функция проекта — [`hydra.utils.instantiate`](https://hydra.cc/docs/advanced/instantiate_objects/overview/). Она создаёт экземпляр Python-класса из YAML-конфига: специальный ключ `_target_` указывает, какой класс импортировать, а остальные поля конфига передаются как аргументы конструктора.

Файл `config/model/catboost.yaml`:

```yaml
_target_: catboost.CatBoostRegressor
learning_rate: 0.05
n_estimators: 100
max_depth: 9
silent: True
```

Код в `app.py`:

```python
from hydra.utils import instantiate

model = instantiate(cfg.model)
```

Эквивалентный Python-код:

```python
from catboost import CatBoostRegressor

model = CatBoostRegressor(
    learning_rate=0.05,
    n_estimators=100,
    max_depth=9,
    silent=True,
)
```

Та же механика работает для loss: `instantiate(cfg.loss)` на основе `config/loss/rmse.yaml` создаёт `src.loss.RmseObjective`.

Практический эффект:

- класс объекта выбирается строкой override (`model=lgbm`), без изменения кода;
- параметры переопределяются из CLI и из ClearML UI единообразно;
- одна и та же механика используется и в `app.py`, и в `sweep_controller.py` (там `instantiate` создаёт диапазоны параметров `DiscreteParameterRange`, `LogUniformParameterRange` и т.п.).

---

## Что логируется в ClearML

Скрипт `app.py`:

1. Инициализирует ClearML Task (проект `HydraLearn`).
2. Печатает итоговый Hydra-конфиг (попадает в CONSOLE).
3. Загружает датасет из ClearML Dataset по `dataset_id`.
4. Делит данные на train/test (70/30, `random_state=42`).
5. Создаёт модель и (опционально) loss через `instantiate`.
6. Обучает модель, считая метрики: `mse`, `rmse`, `r2`.
7. Логирует метрики, модель (zip-архив) и evaluation plots:
   - scatter: actual vs predicted;
   - scatter: residuals vs predicted;
   - line plot: первые 200 предсказаний;
   - таблица с примерами предсказаний.

---

## Рекомендованный рабочий процесс

1. Загрузить датасет: `poetry run python scripts/upload_dataset.py`, указать `dataset_id` в `config/dataset/*.yaml`.
2. Запустить одно обучение (`app.py`) и проверить задачу в ClearML UI: конфиг, метрики, plots, модель.
3. Скопировать ID задачи и вставить в `config/sweep.yaml` → `base_task_id`.
4. Запустить sweep-контроллер и следить за дочерними задачами в подпроекте `HydraLearn/sweeps/<sweep.name>`.

---

## Примечания

- `lenow-clearml.conf` содержит credentials и добавлен в `.gitignore`. Основной способ настройки — `~/clearml.conf` через `clearml-init`; файл с creds в репозитории используйте только при необходимости отдельного профиля.
- Для CPU-запусков достаточно очередей `default` или `cpu`.
- Если агент не видит изменения кода, проверьте доступ к репозиторию и commit на стороне агента — см. `hydra_clearml_oss.md`, раздел про Git SSH/HTTPS.

