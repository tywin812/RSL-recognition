# Распознавание слов русского жестового языка (Slovo)

Классификация изолированных жестов РЖЯ на 1000 слов по короткому видео. Видео обрабатывают две ветки,
их вероятности усредняются с весом (ансамбль):

| Компонент | Вход | Выход | Код |
|---|---|---|---|
| MediaPipe Hand Landmarker | кадры `[T, H, W, 3]` | точки `[T, 42, 3]` + маска `[T, 42]` | `rsl.data.landmarks` |
| Скелетный классификатор (Conv + Transformer) | `x [B, 64, 42, 3]`, `mask [B, 64, 42]` | логиты `[B, 1000]` | `rsl.models.skeleton_transformer` |
| RGB-классификатор (MViTv2-S, Kinetics-400) | `video [B, 3, 32, 224, 224]` | логиты `[B, 1000]` | `rsl.models.video_classifier` |
| Ансамбль | две матрицы вероятностей | `w·p_skel + (1−w)·p_rgb` | `rsl.evaluation.ensemble` |
| Инференс (ONNX Runtime) | видео / поток кадров | top-5 слов (JSON) | `rsl.inference` |
| Веб-сервис (FastAPI) | видео / кадры с камеры | JSON top-5, UI | `rsl.web` |

## Структура

```
configs/                    Hydra-конфиги
  config.yaml               общий конфиг для train / evaluate / export (ветка выбирается через experiment=...)
  experiment/               skeleton, skeleton_mediapipe, rgb, debug_skeleton, debug_rgb (100 классов)
  data/ model/ augment/ trainer/ logger/ paths/
  split.yaml prepare_*.yaml extract_landmarks.yaml ensemble.yaml benchmark.yaml predict.yaml
  inference/default.yaml    настройки инференса (простой YAML, его читает и веб-сервис)
src/rsl/
  data/
    annotations.py          чтение annotations.csv, карта классов, подмножество классов
    split.py                разбиение train/val по user_id, в валидации есть все классы
    landmarks/              раскладка рук, парсер slovo_mediapipe.json, MediaPipe-экстрактор,
                            предобработка точек (общая для обучения и сервиса), хранилище .npz
    video.py                декодирование видео, выбор кадров, letterbox, нормализация (общие для обучения и сервиса)
    augment/                аугментации точек и RGB
    datasets.py datamodule.py
  models/                   SkeletonTransformer, VideoClassifier (MViTv2-S), LightningModule
  evaluation/               метрики (top-1/top-5/macro-F1, матрица ошибок), подбор веса ансамбля
  export/onnx.py            экспорт в ONNX и проверка совпадения с PyTorch
  inference/                SignPredictor (клип) и StreamRecognizer (поток с камеры)
  web/                      FastAPI (POST /predict, WebSocket /stream) и статический UI
  cli/                      стадии пайплайна (точки входа)
tests/                      юнит-тесты и сквозной тест пайплайна на синтетических данных
dvc.yaml                    пайплайн DVC
scripts/download_data.sh    регистрация данных в DVC (dvc import-url) и их загрузка
Dockerfile, Dockerfile.web, docker-compose.yaml, Makefile, pyproject.toml, uv.lock
```

## Установка

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/). Окружение зафиксировано в `uv.lock`.

```bash
uv sync --frozen            # создаёт .venv: torch с CUDA (PyPI-сборка), mediapipe, lightning, hydra, mlflow, dvc, onnxruntime
uv run pre-commit install   # ruff + хуки DVC при коммитах
```

Колёса torch из PyPI уже содержат CUDA. На хосте нужен только драйвер NVIDIA. Для инференса ONNX на GPU замените
`onnxruntime` на `onnxruntime-gpu`. Без этого используется CPU, а `CUDAExecutionProvider` в конфиге просто пропускается.

## Данные

Источник: [hukenovs/slovo](https://github.com/hukenovs/slovo). Скачивать нужно на машине для обучения.

| Файл | Размер | Нужен для |
|---|---|---|
| `slovo_mediapipe.json` | ~1,2 ГБ | скелетной ветки |
| `slovo.zip` (видео, обрезанные по жесту, и `annotations.csv`) | ~16 ГБ | RGB-ветки, разметки, бенчмарка |
| `hand_landmarker.task` (модель MediaPipe) | 7,8 МБ | инференса и `extract_landmarks` |

```bash
bash scripts/download_data.sh     # dvc import-url: в git попадают .dvc-файлы с URL и хешем
uv run dvc repro unpack_videos    # slovo.zip -> data/raw/slovo/ (annotations.csv, train/, test/)
```

`dvc import-url` записывает источник и контрольную сумму, поэтому версия данных хранится в git.
`annotations.csv` лежит внутри `slovo.zip`, так что архив нужен даже для одной скелетной ветки.
Если вы скачали `annotations.csv` отдельно (например, с Kaggle), положите его в
`data/raw/slovo/annotations.csv` и запускайте стадии без `unpack_videos`.

Класс `no_event` (если он есть в разметке) исключается через `exclude_classes` в конфигах.

### Удалённое хранилище DVC

Remote не настроен. Его нужно указать один раз, например:

```bash
uv run dvc remote add -d storage s3://<bucket>/slovo-dvc       # нужен extra: uv sync --extra s3
# или локальный/сетевой диск:
uv run dvc remote add -d storage /mnt/shared/dvc-storage
uv run dvc push      # кэш данных, моделей, предсказаний -> remote
uv run dvc pull      # на другой машине
```

## Пайплайн (DVC)

```
unpack_videos ─┬─ split ───────────────┬─ train@skeleton ─ evaluate@skeleton ─┬─ ensemble ─┐
               ├─ prepare_landmarks ───┘                      export@skeleton ─┤            ├─ benchmark
               └─ prepare_videos ────── train@rgb ──────── evaluate@rgb ───────┘            │
                                                              export@rgb ──────────────────┘
```

| Стадия | Что делает | Результат |
|---|---|---|
| `split` | Делит официальный train на train/val (~15%) по `user_id` с фиксированным seed. Пользователей выбирает жадно, чтобы в валидации были все классы, и проверяет, что пользователи не пересекаются | `splits/train_val_split.csv`, `splits/classes.txt`, `metrics/split.json` |
| `prepare_landmarks` | Потоково разбирает `slovo_mediapipe.json` и раскладывает руки по двум слотам | `data/processed/landmarks.npz` |
| `prepare_videos` | Уменьшает видео до 256 px по длинной стороне, чтобы RGB-ветка быстрее читала данные | `data/processed/videos_256/` |
| `train@<ветка>` | Обучение (Lightning, логирование в MLflow) | `models/<ветка>/best.ckpt` |
| `evaluate@<ветка>` | Вероятности на val и test, метрики, самые частые пары ошибок, худшие классы | `predictions/`, `metrics/<ветка>.json`, `reports/` |
| `ensemble` | Подбирает вес `w` по сетке **только на val** и считает метрики всех вариантов на test | `metrics/ensemble.json`, `models/onnx/ensemble.json` |
| `export@<ветка>` | Экспорт в ONNX и проверка совпадения с PyTorch в ONNX Runtime | `models/onnx/<ветка>.onnx` и `.json` (классы и параметры предобработки) |
| `benchmark` | Задержка на клип и FPS потока для быстрого и точного режимов | `metrics/latency.json` |

```bash
uv run dvc repro                                   # весь пайплайн
uv run dvc repro train@skeleton evaluate@skeleton  # одна ветка (или: make skeleton)
uv run dvc metrics show                            # split, landmarks, skeleton, rgb, ensemble, latency
uv run dvc plots show reports/ensemble_weight_curve.csv
uv run dvc exp run -n mvit-lr3e-4 --set-param configs/experiment/rgb.yaml:optimizer.lr=3e-4
uv run dvc exp show
```

Каждая стадия запускается и без DVC, например `uv run python -m rsl.cli.train experiment=rgb`.

Необязательная стадия: `uv run python -m rsl.cli.extract_landmarks` заново извлекает точки нашим
экстрактором MediaPipe (тем же, что в сервисе). Тогда скелетную ветку можно обучать на них:
`experiment=skeleton_mediapipe`. Это устраняет возможное расхождение между версиями MediaPipe в датасете и в сервисе.

## Конфигурация (Hydra)

Гиперпараметры хранятся в `configs/`, ветка выбирается группой `experiment`:

```bash
uv run python -m rsl.cli.train experiment=debug_skeleton            # отладка пайплайна на 100 классах
uv run python -m rsl.cli.train experiment=skeleton model.depth=8 model.dim=384 optimizer.lr=5e-4
uv run python -m rsl.cli.train experiment=rgb data.batch_size=4 trainer.accumulate_grad_batches=8
uv run python -m rsl.cli.train -m experiment=skeleton model.dropout=0.1,0.2,0.3   # multirun
```

- Seed (`seed: 42`) фиксируется для `random`, `numpy` и `torch`, а также в `L.seed_everything(workers=True)`. Его же использует разбиение (`configs/split.yaml`).
- Логи Hydra и чекпоинты каждого запуска сохраняются в `outputs/<name>/<время>/`. Лучший чекпоинт копируется в `models/<name>/best.ckpt`.
- `evaluate` и `export` используют тот же `configs/config.yaml`, поэтому передавайте им тот же `experiment=...`.

Значения по умолчанию:
- **скелетная ветка**: 64 кадра; признаки: координаты, координаты относительно запястья, скорости, расстояния внутри кисти, маска; 6 блоков Conv1d + MHSA, dim 256; AdamW lr 1e-3, cosine schedule с warmup, label smoothing 0.1; 150 эпох; аугментации: отражение со сменой рук, поворот/масштаб/сдвиг, изменение скорости, обрезка, выпадение кадров, рук и пальцев;
- **RGB-ветка**: MViTv2-S, 32 кадра с шагом 2 (как MViTv2-small-32-2 у авторов Slovo). Таблицы temporal relative position весов Kinetics интерполируются с 16 до 32 кадров. letterbox 224, lr 1e-4 (у головы ×10), bf16, batch 8 × accumulate 4, 30 эпох с early stopping;
- выпадение точек учитывается маской: пропущенные точки обнуляются, а кадры без рук исключаются из attention и pooling.

## Трекинг экспериментов (MLflow)

По умолчанию трекинг пишется в `sqlite:///mlflow.db` в корне репозитория. Адрес меняется переменной `MLFLOW_TRACKING_URI`.

```bash
make mlflow-ui                                  # http://127.0.0.1:5000
# общий сервер для команды:
docker compose up -d mlflow
export MLFLOW_TRACKING_URI=http://<host>:5000
```

Что логируется (эксперимент `slovo-rsl`):
- `train-<ветка>`: весь конфиг Hydra как параметры; теги `git_commit`, `data.split_md5`, md5 выходов из `dvc.lock`;
  кривые loss, top-1, top-5, macro-F1 и lr; лучший чекпоинт, `config.yaml`, `classes.txt`;
- в тот же run стадии `evaluate` и `export` добавляют `final_val/*` и `final_test/*`, CSV с парами ошибок и худшими классами,
  ONNX-модель и результат проверки совпадения с PyTorch;
- `ensemble`: вес `w`, метрики веток и ансамбля на val и test, кривая top-1 от `w`;
- `benchmark`: задержка (mean, p95) и FPS потока для обоих режимов.

## Docker

```bash
make docker-build                       # образ rsl:latest (окружение строго по uv.lock)
docker run --rm --gpus all --shm-size=16g -v $PWD:/workspace rsl:latest dvc repro
docker compose --profile train up train # обучение и сервер MLflow вместе
```

Для `--gpus` на хосте нужен nvidia-container-toolkit. Это образ для обучения и пакетного инференса.
Образ веб-сервиса собирается на его основе (`FROM rsl:latest`):

```bash
make docker-web-build                   # rsl:latest + rsl-web:latest
make docker-web                         # http://127.0.0.1:8000
# или через compose (сначала нужен rsl:latest):
docker compose --profile web up -d --build web
```

## Веб-сервис

```bash
make web                                # http://127.0.0.1:8000 (UI), /docs — OpenAPI
uv run uvicorn rsl.web.app:app --host 0.0.0.0 --port 8000
```

- `GET /health` — загруженная ветка, наличие RGB, число классов;
- `GET /classes` — список слов;
- `POST /predict` — `multipart/form-data`: `file`, `mode=fast|accurate`, `top_k` (1..20);
- `WebSocket /stream?mode=fast` — бинарные JPEG-кадры, текстовые команды `{"action":"reset"}` и `{"action":"ping"}`.

```bash
curl -F file=@clip.mp4 -F mode=fast -F top_k=5 http://127.0.0.1:8000/predict
```

UI умеет загрузить видео (с автопросмотром и повтором) и распознавать с камеры. Для видео из датасета
показывается правильный ответ из `annotations.csv` и совпал ли top-1. Настройки: `RSL_INFERENCE_CONFIG`
(по умолчанию `configs/inference/default.yaml`), `RSL_ANNOTATIONS` (по умолчанию
`data/raw/slovo/annotations.csv`) и `RSL_MAX_UPLOAD_MB` (по умолчанию 200).
Если `skeleton_name` из конфига не экспортирован, сервис автоматически берёт `gru`;
без `rgb.onnx` режим `accurate` откатывается на `fast`.

### Камера и HTTPS

Chrome и Firefox дают доступ к `getUserMedia` только в secure context: по `https://` или на
`http://localhost`. Если открыть `http://<IP-ПК>:8000` с другого устройства, `navigator.mediaDevices`
отсутствует, и камера не включится. Варианты:

```bash
# 1. SSH-туннель с ноутбука (сервис на ПК уже слушает 0.0.0.0:8000)
ssh -L 8000:127.0.0.1:8000 user@<IP-ПК>
# затем открыть на ноутбуке http://localhost:8000

# 2. HTTPS reverse proxy, например Caddy с локальным сертификатом (mkcert)
# 3. Временный флаг Chrome (только для доверенной локальной сети):
google-chrome --unsafely-treat-insecure-origin-as-secure=http://<IP-ПК>:8000 \
  --user-data-dir=/tmp/chrome-rsl
```

## Инференс: API для веб-сервиса

Для сервиса нужен хотя бы один экспортированный скелетный ONNX (`skeleton` или `gru`) и
`models/mediapipe/hand_landmarker.task`; `rgb.onnx`, `ensemble.json` и RGB-метаданные опциональны.
Их можно получить через `dvc pull`. Сам PyTorch при инференсе не используется.

```python
from rsl.inference import SignPredictor, StreamRecognizer

predictor = SignPredictor.from_config("configs/inference/default.yaml")

# POST /predict: целый клип; mode="fast" (только скелетная ветка) или "accurate" (ансамбль)
predictor.predict_video("clip.mp4", mode="accurate", top_k=5)
# {"top_k": [{"word": "привет", "prob": 0.83}, ...], "latency_ms": 120.4, "mode": "accurate",
#  "hands_detected": true, "timings_ms": {"mediapipe_ms": ..., "skeleton_ms": ..., "rgb_ms": ..., "decode_ms": ...}}
predictor.predict_frames(frames_rgb_uint8, fps=30, mode="fast")       # кадры уже в памяти [N, H, W, 3] RGB

# WebSocket /stream: свой распознаватель на каждое соединение
stream = StreamRecognizer(predictor, mode="fast", **cfg.stream)       # cfg = OmegaConf.load(...)
state = stream.push(frame_rgb)    # None или (каждые `stride` кадров):
# {"status": "gesture", "word": "привет", "prob": 0.91, "new_word": true, "top_k": [...], "latency_ms": 6.2}
# {"status": "no_gesture", "word": null, "new_word": false, "top_k": [...], ...}
stream.reset(); stream.close()
```

- Потоковый режим работает так: MediaPipe обрабатывает каждый кадр один раз, классификация запускается по окну последних `window` кадров каждые `stride` кадров. Вероятности сглаживаются через EMA. При уверенности ниже `threshold` возвращается `no_gesture`. Слово отправляется один раз (`new_word: true`) и повторяется только после смены слова или паузы.
- MediaPipe в режиме VIDEO хранит состояние трекинга, поэтому объекты не потокобезопасны: нужен один `SignPredictor` на процесс или воркер и свой `StreamRecognizer` на каждое соединение.
- Без `rgb.onnx` работает только `mode="fast"`, а `StreamRecognizer` сам переключается на него.
- Предобработка (`rsl.data.landmarks.preprocessing`, `rsl.data.video`) общая с обучением.

Проверка из командной строки:

```bash
uv run python -m rsl.cli.predict video=path/to/clip.mp4 mode=accurate
```

## Тесты

```bash
uv run pytest -m "not slow"   # юнит-тесты (~10 с)
uv run pytest                 # + сквозной прогон всех стадий на синтетических данных и экспорт MViTv2-S в ONNX (~5 мин, CPU)
```

Тесты инференса используют `models/mediapipe/hand_landmarker.task` (или путь из `RSL_HAND_LANDMARKER`). Без этого файла они пропускаются.

## Что проверить на реальных данных

Формат файлов Slovo взят из README репозитория и чужих проектов, сами данные в этой работе не скачивались.
Поэтому парсеры сделаны терпимыми к вариантам формата. Перед первым обучением проверьте:
- `slovo_mediapipe.json`: ожидается `{attachment_id: [ {"hand 1": [{x,y,z}×21], "hand 2": [...]}, ... ]}`.
  Также поддерживаются точки списками `[x, y, z]`, кадры списками рук и лишний `"hand 3"`, который игнорируется.
  После `prepare_landmarks` в `metrics/landmarks.json` должно быть `videos_missing` около 0 (без учёта `no_event`)
  и разумная доля `frames_with_hands_share`;
- `annotations.csv`: разделитель (таб или запятая) определяется автоматически. Нужны столбцы `attachment_id`, `user_id`, `text`, `train`.
  Если в архиве другой путь, переопределите `paths.annotations`;
- `metrics/split.json`: `user_overlap = 0`, `val_classes = classes`, `val_fraction ≈ 0.15`.
