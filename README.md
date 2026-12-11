# Распознавание слов русского жестового языка (Slovo)

## О проекте

Система распознаёт жесты русского жестового языка (РЖЯ) в двух режимах:
- **по видеофайлу**: на вход короткое видео (1–5 с) с одним жестом, на выходе распознанное слово и top-5 вариантов
  с вероятностями;
- **в реальном времени**: на вход поток кадров с веб-камеры, на выходе слово по мере его показа. Если уверенность
  ниже порога, возвращается «нет жеста».

Задача: классификация изолированных жестов на 1000 классов-слов, датасет [Slovo](https://github.com/hukenovs/slovo)
(SberDevices, 20 видео на слово, разбиение train/test по людям).

Видео обрабатывают две независимые ветки, их вероятности усредняются с весом, который подбирается на валидации.
Для сравнения обучен ещё GRU-бейзлайн.

| Модель | Вход | top-1 test, % | top-5 test, % | macro-F1 test, % |
|---|---|---|---|---|
| Бейзлайн: GRU по точкам рук | точки рук | 57,9 | 81,5 | 57,0 |
| Скелетный классификатор (Conv + Transformer) | точки рук | 59,7 | 83,5 | 58,5 |
| RGB-классификатор (MViTv2-S) | кадры видео | 55,2 | 80,8 | 53,2 |
| **Ансамбль** (0,35 · скелет + 0,65 · RGB) | оба | **65,6** | **89,3** | **64,2** |

Метрики посчитаны на тестовой выборке Slovo (5000 видео, новые люди), вес ансамбля выбран только на валидации.
Источник: `metrics/*.json`, обновляются стадиями DVC.

Оба режима (файл и камера) доступны в двух вариантах: **fast** (MediaPipe и скелетная ветка) и **accurate** (ансамбль).
Веб-интерфейс позволяет загрузить видео или включить камеру.

## Setup

Нужны Linux, Python 3.12, [uv](https://docs.astral.sh/uv/) и git.

```bash
git clone <repo> && cd RSL-recognition
uv sync --frozen                 # создаёт .venv со всеми зависимостями обучения и сервиса
uv run pre-commit install        # ruff и хуки DVC при commit / push / checkout
```

Данные и модель MediaPipe версионируются в DVC (`dvc import-url` сохраняет URL и хеш источника в `.dvc`-файлах).
Хранилище DVC (remote) нужно указать один раз:

```bash
uv run dvc remote add -d storage s3://<bucket>/slovo-dvc      # для S3: uv sync --frozen --extra s3
# или общий диск: uv run dvc remote add -d storage /mnt/shared/dvc-storage
uv run dvc pull                                               # забрать данные и артефакты, если они уже загружены
```

Первичная загрузка данных (если в remote их ещё нет):

```bash
bash scripts/download_data.sh          # slovo_mediapipe.json (~1,2 ГБ), slovo.zip (~16 ГБ), hand_landmarker.task
uv run dvc repro unpack_videos         # slovo.zip -> data/raw/slovo/ (annotations.csv и видео)
uv run dvc push                        # сохранить в remote
```

Скелетной ветке нужны `slovo_mediapipe.json` и `annotations.csv`. Файл `annotations.csv` лежит внутри `slovo.zip`.
Видео нужны RGB-ветке, бенчмарку и веб-интерфейсу.

**Трекинг экспериментов (MLflow).** По умолчанию запуски пишутся в `sqlite:///mlflow.db`. Общий сервер для команды:

```bash
docker compose up -d mlflow                      # http://<host>:5000
export MLFLOW_TRACKING_URI=http://<host>:5000    # перед обучением
make mlflow-ui                                   # либо локальный интерфейс на http://127.0.0.1:5000
```

**Docker.** `make docker-build` собирает образ `rsl:latest` для обучения строго по `uv.lock`, `make docker-train`
запускает в нём `dvc repro`.

## Train

Гиперпараметры хранятся в Hydra-конфигах `configs/`, модель выбирается группой `experiment`
(`skeleton`, `rgb`, `gru`, а также `debug_skeleton`, `debug_rgb`, `debug_gru` на 100 классах для проверки пайплайна).
Каждая стадия запускается и отдельной командой, и через DVC. Seed (`seed: 42`) фиксируется для `random`, `numpy`
и `torch`.

### 1. Подготовка данных

```bash
uv run python -m rsl.cli.split               # train/val по user_id, в val все классы -> splits/, metrics/split.json
uv run python -m rsl.cli.prepare_landmarks   # slovo_mediapipe.json -> data/processed/landmarks.npz
uv run python -m rsl.cli.prepare_videos      # видео -> data/processed/videos_256/ (сжатие до 256 px для RGB-ветки)
```

Дополнительная стадия: `uv run python -m rsl.cli.extract_landmarks` заново извлекает точки тем же MediaPipe, что
и в сервисе. Скелетную ветку на них можно обучить командой `experiment=skeleton_mediapipe`.

### 2. Обучение, оценка и подбор ансамбля

```bash
# скелетный классификатор
uv run python -m rsl.cli.train experiment=skeleton
uv run python -m rsl.cli.evaluate experiment=skeleton    # предсказания и метрики на val и test

# RGB-классификатор (MViTv2-S)
uv run python -m rsl.cli.train experiment=rgb
uv run python -m rsl.cli.evaluate experiment=rgb

# GRU-бейзлайн
uv run python -m rsl.cli.train experiment=gru
uv run python -m rsl.cli.evaluate experiment=gru

# ансамбль: подбор веса на val, метрики на test
uv run python -m rsl.cli.ensemble                        # skeleton=skeleton rgb=rgb, можно переопределить
```

Гиперпараметры меняются из командной строки, возможны и многократные запуски:

```bash
uv run python -m rsl.cli.train experiment=skeleton model.depth=8 model.dim=384 optimizer.lr=5e-4
uv run python -m rsl.cli.train experiment=rgb data.batch_size=4 trainer.accumulate_grad_batches=2
uv run python -m rsl.cli.train -m experiment=skeleton model.dropout=0.1,0.2,0.3
uv run python -m rsl.cli.train experiment=debug_skeleton            # проверка на 100 классах
```

`evaluate` и `export` читают тот же конфиг, поэтому им передаётся тот же `experiment=...`. Лучший чекпоинт
(по `val/top1`) сохраняется в `models/<experiment>/best.ckpt`, логи Hydra лежат в `outputs/<experiment>/<время>/`.

### 3. Весь пайплайн через DVC

```bash
uv run dvc repro                                    # все стадии, пересчитываются только изменившиеся
uv run dvc repro train@skeleton evaluate@skeleton   # одна ветка (make skeleton / make rgb)
uv run dvc dag                                      # граф стадий
uv run dvc metrics show                             # метрики всех стадий
uv run dvc exp run -n lr3e-4 --set-param configs/experiment/rgb.yaml:optimizer.lr=3e-4
```

### 4. Что сохраняется

| Результат | Где |
|---|---|
| Чекпоинты, карта классов, конфиг запуска | `models/<experiment>/` |
| Вероятности на val и test | `predictions/<experiment>_{val,test}.npz` |
| Метрики (top-1, top-5, macro-F1) | `metrics/<experiment>.json`, `metrics/ensemble.json` |
| Самые частые пары ошибок и худшие классы | `reports/<experiment>_{val,test}_*.csv` |
| Кривая качества ансамбля по весу `w` | `reports/ensemble_weight_curve.csv` |

В MLflow (эксперимент `slovo-rsl`) логируются: весь конфиг Hydra, коммит git, хеши данных из `dvc.lock`, кривые loss и метрик
по эпохам, финальные метрики val/test, чекпоинт, отчёты об ошибках и ONNX-модель.

## Production preparation

Для работы сервиса нужны модели в формате ONNX, поэтому PyTorch и чекпоинты при инференсе не используются.

```bash
uv run python -m rsl.cli.export experiment=skeleton    # models/onnx/skeleton.onnx + skeleton.json
uv run python -m rsl.cli.export experiment=rgb         # models/onnx/rgb.onnx + rgb.json
uv run python -m rsl.cli.ensemble                      # models/onnx/ensemble.json (вес w)
uv run python -m rsl.cli.benchmark                     # задержка и FPS -> metrics/latency.json (нужны видео датасета)
# или: uv run dvc repro export@skeleton export@rgb ensemble benchmark
```

Что делает экспорт: модель выгружается в ONNX (opset 18, динамический размер батча), после чего на реальном батче
проверяется, что результат ONNX Runtime совпадает с PyTorch (допуск `1e-3`, иначе стадия падает). Вместе с моделью
записывается `<name>.json`: карта классов, форма входов и параметры предобработки (число кадров, размер, нормализация),
чтобы сервис не зависел от конфигов обучения. Результат проверки и ONNX-файлы попадают и в MLflow.

**Комплект поставки** (всё это достаточно для запуска, остальной репозиторий нужен только для обучения):

| Артефакт | Назначение |
|---|---|
| `models/onnx/skeleton.onnx`, `skeleton.json` | скелетная ветка (режим fast); вместо неё можно экспортировать `gru` |
| `models/onnx/rgb.onnx`, `rgb.json` | RGB-ветка (режим accurate); без неё работает только fast |
| `models/onnx/ensemble.json` | вес ансамбля, подобранный на валидации |
| `models/mediapipe/hand_landmarker.task` | модель MediaPipe Hand Landmarker (7,8 МБ), входит в DVC |
| `configs/inference/default.yaml` | пути, провайдеры ONNX Runtime, параметры потокового режима |
| `src/rsl/` и `requirements-infer.txt` | код инференса и его минимальные зависимости |

Артефакты версионируются в DVC (`dvc push` / `dvc pull`). Готовый образ веб-сервиса собирается поверх образа обучения:

```bash
make docker-web-build        # rsl:latest и rsl-web:latest
make docker-web              # http://127.0.0.1:8000, модели и конфиги монтируются из ./models и ./configs
```

## Infer

Код предсказания (`src/rsl/inference/`) отделён от обучения и не импортирует torch, lightning, hydra, pandas и mlflow.
Ему нужны только numpy, opencv, mediapipe, onnxruntime и omegaconf (`requirements-infer.txt`). Оба режима работают
и на CPU. На GPU используется `CUDAExecutionProvider`, если установлен `onnxruntime-gpu`.

```bash
# окружение только для инференса (без зависимостей обучения)
uv venv --python 3.12 .venv-infer && uv pip install --python .venv-infer/bin/python -r requirements-infer.txt
uv run dvc pull                              # ONNX-модели, ensemble.json и hand_landmarker.task (или скопируйте комплект поставки)

PYTHONPATH=src .venv-infer/bin/python -m rsl.inference path/to/clip.mp4 --mode fast
PYTHONPATH=src .venv-infer/bin/python -m rsl.inference path/to/clip.mp4 --mode accurate --top-k 5
```

Если окружение для обучения уже установлено, то вместо этого работает `uv run python -m rsl.inference ...`.

**Формат входных данных.** Видеофайл mp4 или webm длиной 1–5 с, в кадре один человек, который показывает один жест
(как в Slovo). Разрешение и ориентация могут быть любыми, длинная сторона уменьшается до 640 px. Должны быть
видны руки. В потоковом режиме на вход подаются RGB-кадры камеры.

**Формат ответа** (значения в примере условные):

```json
{
  "top_k": [{"word": "привет", "prob": 0.83}, {"word": "здравствуйте", "prob": 0.07}],
  "latency_ms": 120.4,
  "mode": "accurate",
  "hands_detected": true,
  "timings_ms": {"decode_ms": 12.0, "mediapipe_ms": 60.1, "skeleton_ms": 4.2, "rgb_ms": 40.3}
}
```

**Пример входных данных.** Подойдёт любой клип из Slovo: после `dvc repro unpack_videos` видео лежат в `data/raw/slovo/`,
а правильные слова указаны в `data/raw/slovo/annotations.csv` (поля `attachment_id` и `text`).

### Веб-сервис

```bash
make web        # uvicorn rsl.web.app:app, http://127.0.0.1:8000 (интерфейс), /docs (OpenAPI)
curl -F file=@clip.mp4 -F mode=fast -F top_k=5 http://127.0.0.1:8000/predict
```

| Метод | Описание |
|---|---|
| `GET /health` | загруженная скелетная ветка, наличие RGB, число классов |
| `GET /classes` | список слов |
| `POST /predict` | `multipart/form-data`: `file`, `mode=fast\|accurate`, `top_k` (1…20) |
| `WebSocket /stream?mode=fast` | бинарные JPEG-кадры на входе, состояния распознавания на выходе; команды `{"action":"reset"}`, `{"action":"ping"}` |

Настройки через переменные окружения: `RSL_INFERENCE_CONFIG` (по умолчанию `configs/inference/default.yaml`),
`RSL_ANNOTATIONS` (для показа правильного ответа на видео из датасета), `RSL_MAX_UPLOAD_MB` (по умолчанию 200).
Если скелетная модель из конфига не экспортирована, сервис берёт `gru`; без `rgb.onnx` режим accurate работает как fast.

Камера в браузере работает только по HTTPS или на `localhost`. С другого устройства откройте сервис через SSH-туннель:
`ssh -L 8000:127.0.0.1:8000 user@<host>`, затем `http://localhost:8000`.
