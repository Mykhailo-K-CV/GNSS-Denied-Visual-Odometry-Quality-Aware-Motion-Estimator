# VO-GNSS-Guard

**GNSS-Denied Visual Odometry & Quality-Aware Motion Estimator for UAV / UGV**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B%20%7C%205.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Typer CLI](https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-009688)](https://typer.tiangolo.com/)
[![Tests](https://img.shields.io/badge/Pytest-17%20passed-2ea44f)](tests/)

**VO-GNSS-Guard** — це модульна система 2D візуальної одометрії (Visual Odometry, VO) реального часу з контролем якості зображення, робастною геометричною оцінкою руху, живим інженерним HUD, профілюванням затримок по стадіях та структурованим експортом телеметрії.

Система створена для задач автономної навігації без супутникового сигналу (**GNSS-denied**), де критичними є не лише точність оцінки зміщення й курсу, а й **передбачувана поведінка під час деградації відеопотоку** (motion blur, сутінки, дим/туман, дисторсія ширококутної оптики, динамічні об'єкти в кадрі) та **детермінована продуктивність у реальному часі**.

---

## Зміст

- [Навіщо потрібен проєкт та де він корисний](#навіщо-потрібен-проєкт-та-де-він-корисний)
- [Ключові можливості](#ключові-можливості)
- [Архітектура та логіка роботи](#архітектура-та-логіка-роботи)
- [Структура проєкту](#структура-проєкту)
- [Встановлення](#встановлення)
- [Швидкий старт та CLI](#швидкий-старт-та-cli)
- [Інтерактивний Live-HUD та керування](#інтерактивний-live-hud-та-керування)
- [Використання через Python API](#використання-через-python-api)
- [Конфігурація (`configs/default.yaml`)](#конфігурація-configsdefaultyaml)
- [Інженерні бенчмарки та перевірка на реальних даних](#інженерні-бенчмарки-та-перевірка-на-реальних-даних)
- [Тестування та контроль якості](#тестування-та-контроль-якості)
- [Обмеження та Roadmap](#обмеження-та-roadmap)

---

## Навіщо потрібен проєкт та де він корисний

У реальній робототехніці супутникова навігація (GPS / Galileo / GLONASS) є вразливим єдиним джерелом позиції. Вона зникає або стає недостовірною під дією РЕБ (jamming / spoofing), у щільній міській забудові, під перекриттями, у тунелях, ангарах і під час інспекції промислових об'єктів.

Водночас «наївний» оптичний потік ламається у перші секунди реального польоту чи руху:
- **Ширококутна оптика** викривлює геометрію на периферії кадру й псує оцінку обертання та масштабу.
- **Різкі вібрації / motion blur** породжують хаотичні стрибки координат (дрейф).
- **Сутінки, дим або низький контраст** позбавляють трекер стабільних ключових точок.
- **Рухомий транспорт, люди, гілки чи тіні** (outliers) зсувають усереднений оптичний потік у хибному напрямку.

**VO-GNSS-Guard** вирішує ці проблеми системно, об'єднуючи швидку LUT-андисторсію, адаптивний Quality Gate, сітковий детектор ознак, двосторонній PyrLK, робастний RANSAC і прозору діагностику кожного кадру.

### Практичні сценарії застосування
- **UAV / БПЛА у GNSS-denied середовищі**: локальна візуальна одометрія, утримання позиції (optical flow hold), оцінка зносу вітром та резервний dead-reckoning контур для надирної камери.
- **UGV / НРК та складська робототехніка**: оцінка пройденого шляху й курсу на текстурованих поверхнях усередині приміщень, тунелів і підземних споруд.
- **Інспекція інфраструктури**: мости, ЛЕП, дамби, промислові цехи — місця з багатопроменевим відбиттям або повною відсутністю GNSS.
- **R&D та інженерний бенчмаркінг**: готовий стенд для порівняння моделей руху (`affine_partial` vs `homography`), оцінки впливу калібрування, профілювання затримок (`mean / p50 / p95 / max`) та візуального аудиту проблемних кадрів.

---

## Ключові можливості

| Підсистема | Що реалізовано |
|---|---|
| **Калібрування та андисторсія** | Калібрування по шахівниці (`vo-guard calibrate`), імпорт `.yaml` / `.json` та NumPy `.npz` (`CameraCalibration.from_npz`), передрозраховані fixed-point LUT карти (`CV_16SC2`) для швидкого `cv2.remap`, безпечний `RAW_UNCALIBRATED` fallback та автоматичне масштабування матриці `K` при зміні розширення. |
| **Quality Gate & CLAHE** | Оцінка різкості (дисперсія Лапласіана), середньої яскравості та контрасту (STD). Пропуск критично розмитих кадрів (`DEGRADED_BLUR`) без внесення шуму в траєкторію; адаптивне вмикання CLAHE при сутінках, пересвітленні або низькому контрасті. |
| **Одометрія** | Рівномірний **Grid Shi-Tomasi** (сітка `4×4` для уникнення кластеризації кутів), **PyrLK** із **Forward-Backward verification**, центрований **RANSAC** (`affine_partial` 4 DoF або `homography` 8 DoF із SVD полярним розкладом) та інтеграція 2D-пози у світовій системі **ENU** за середнім курсом (*midpoint yaw*). |
| **Візуальне спостереження** | Інформативний `TrajectoryHUD` (вектори inliers/outliers із легендою, захист від застарілих векторів на пропущених кадрах, 2D-карта ENU з динамічною шкалою, курсом `yaw` і опційним накладанням ground truth). Інтерактивне live-вікно `--show` з адаптивним масштабуванням, паузою, скріншотами та безпечним **headless-fallback** (Docker / CI / SSH). |
| **Профілювання та експорт** | Постадійні таймінги (`capture_preprocess`, `optical_flow`, `ransac_pose`, `render_export`, `total`) із `mean / p50 / p95 / max` та FPS. Експорт у `telemetry.csv`, `summary.json`, `vo_hud.mp4` та авто-експорт скріншотів `snapshots/` за подіями чи інтервалом. |

---

## Архітектура та логіка роботи

### Наскрізний конвеєр обробки кадру

```mermaid
flowchart LR
    A["Вхідний кадр BGR<br/>(Video / Camera)"] --> B["Stage 1: FrameUndistorter<br/>CV_16SC2 LUT remap або RAW"]
    B --> C["Stage 1: QualityGate<br/>Laplacian Blur / Brightness / STD<br/>+ Adaptive CLAHE"]
    C -->|"blur < threshold"| D["DEGRADED_BLUR<br/>Пропуск оцінки руху<br/>(без хибних векторів)"]
    C -->|"OK / Enhanced Gray"| E["Stage 2: Grid Shi-Tomasi<br/>+ PyrLK Optical Flow<br/>+ Forward-Backward Check"]
    E --> F["Stage 3: Centered RANSAC<br/>affine_partial (4 DoF) або<br/>homography (8 DoF + SVD)"]
    F --> G["Midpoint ENU Pose Integration<br/>(X, Y, Yaw, Distance)"]
    D --> H["Stage 4: TrajectoryHUD<br/>+ SnapshotExporter<br/>+ LiveDisplayViewer"]
    G --> H
    H --> I["Експорт артефактів<br/>vo_hud.mp4 / telemetry.csv<br/>summary.json / snapshots/"]
```

### Як працює кожен етап

#### 1. Калібрування та швидка андисторсія (`calibration/`)
Замість повторного обчислення нелінійної моделі дисторсії для кожного пікселя на кожному кадрі (`cv2.undistort`), `FrameUndistorter` один раз будує fixed-point таблиці відповідності (`cv2.initUndistortRectifyMap(..., cv2.CV_16SC2)`), після чого кожен кадр коригується через `cv2.remap`.
- Це дає **понад 10× прискорення** на HD-кадрах за практично ідентичної точності інтерполяції (`mean abs diff < 2.5` на 8-бітному зображенні).
- Підтримується масштабування внутрішньої матриці `K`, якщо розширення відео відрізняється від розширення калібрування, а також робота без файлу калібрування (`RAW_UNCALIBRATED`).

#### 2. Quality Gate та адаптивний CLAHE (`preprocessing/quality_gate.py`)
Для кожного кадру обчислюються три метрики:
- **Різкість**: $\text{blur\_score} = \operatorname{Var}(\nabla^2 I)$ (дисперсія оператора Лапласіана). Якщо значення нижче `blur_threshold` і ввімкнено `skip_critically_blurred`, кадр позначається як `DEGRADED_BLUR`, оцінка руху пропускається, а поза та опорні треки не забруднюються шумом.
- **Експозиція та контраст**: середнє значення яскравості $\mu$ та стандартне відхилення $\sigma$. При низькому контрасті ($\sigma < \text{low\_contrast\_std}$), сутінках ($\mu < \text{low\_brightness\_mean}$) або пересвітленні ($\mu > \text{high\_brightness\_mean}$) автоматично застосовується локальне вирівнювання гістограми **CLAHE**.

#### 3. Сітковий детектор та двосторонній трекінг (`odometry/features.py`, `odometry/estimator.py`)
- **`GridFeatureExtractor`** ділить кадр на сітку `grid_rows × grid_cols` (типово `4×4`) з квотою точок на кожну комірку та маскою виключення радіусом `min_feature_distance` навколо вже активних треків. Це гарантує геометрично збалансоване покриття всього кадру, що критично для точної оцінки обертання.
- Поповнення ознак запускається автоматично, коли кількість активних треків падає нижче `max_features × replenish_threshold_ratio`.
- **`track_optical_flow`** виконує пірамідальний Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) вперед ($I_{t-1} \to I_t$) та назад ($I_t \to I_{t-1}$). Точки, що вийшли за межі кадру або мають помилку зворотного повернення $\|p_0 - p_{\text{back}}\|_2 > \text{fb\_error\_threshold\_px}$, відсіюються ще до RANSAC.

#### 4. Центрований RANSAC та інтеграція пози в ENU (`odometry/estimator.py`)
Перед геометричною оцінкою координати пар точок центруються відносно центру зображення $(c_x, c_y)$, щоб поворот навколо оптичної осі не викликав фіктивного зміщення трансляції:
- **`affine_partial` (4 DoF)** — `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC)`: оцінює зміщення $(t_x, t_y)$, поворот $\Delta\psi$ та ізотропний масштаб $s$. Оптимальний баланс швидкості й стійкості для надирної зйомки.
- **`homography` (8 DoF)** — `cv2.findHomography(..., method=cv2.RANSAC)` із полярним SVD-розкладом верхнього лівого блоку $2\times 2$ для виділення ортогональної матриці повороту $\Delta\psi$ та масштабу при перспективному нахилі планарної сцени.

**Конвенції координат та інтеграція:**
- Кадр зображення: $+u$ праворуч, $+v$ униз.
- Система корпусу (2D Body, надирна камера):
  $$\Delta x_{\text{body}} = -t_x \cdot s_{\text{mpp}}, \qquad \Delta y_{\text{body}} = t_y \cdot s_{\text{mpp}}$$
  де масштаб $s_{\text{mpp}}$ (метрів на піксель) або береться з `meters_per_pixel`, або автоматично обчислюється як $\text{GSD} = \frac{\text{altitude\_m}}{f_{\text{avg}}}$ за наявності калібрування `K` та висоти `altitude_m`.
- Світова система **ENU** ($+X$ Схід, $+Y$ Північ, $+\psi$ проти годинникової стрілки, $\psi = 0$ — на Північ) з інтеграцією по середньому курсу $\psi_{\text{mid}} = \psi_{t-1} + \frac{1}{2}\Delta\psi$ для зменшення похибки дискретизації:
  $$\Delta X = \cos(\psi_{\text{mid}})\,\Delta x_{\text{body}} - \sin(\psi_{\text{mid}})\,\Delta y_{\text{body}}$$
  $$\Delta Y = \sin(\psi_{\text{mid}})\,\Delta x_{\text{body}} + \cos(\psi_{\text{mid}})\,\Delta y_{\text{body}}$$

---

## Структура проєкту

```text
vo-gnss-guard/
├── pyproject.toml                       # Залежності, точка входу CLI `vo-guard`, налаштування pytest/ruff
├── README.md                            # Документація проєкту
├── configs/
│   └── default.yaml                     # Базова YAML-конфігурація всіх етапів пайплайну
├── src/
│   └── vo_gnss_guard/
│       ├── __init__.py                  # Версія пакету
│       ├── config.py                    # Pydantic v2 моделі конфігурації з валідацією
│       ├── types.py                     # Строго типізовані dataclass/StrEnum (Telemetry, Pose2D, Summary)
│       ├── pipeline.py                  # Оркестратор VisualOdometryPipeline (end-to-end цикл)
│       ├── cli.py                       # Typer + Rich CLI (`run`, `calibrate`, `benchmark`)
│       ├── calibration/
│       │   ├── calibrator.py            # Калібрування по шахівниці, YAML/JSON/NPZ серіалізація
│       │   └── undistorter.py           # Precomputed CV_16SC2 remap LUT + RAW fallback
│       ├── preprocessing/
│       │   └── quality_gate.py          # Оцінка blur/brightness/contrast + адаптивний CLAHE
│       ├── odometry/
│       │   ├── features.py              # GridFeatureExtractor (сітковий Shi-Tomasi)
│       │   └── estimator.py             # PyrLK + FB-check + RANSAC + Midpoint ENU Pose
│       ├── metrics/
│       │   ├── profiler.py              # StageTimer та LatencyProfiler (mean/p50/p95/max, FPS)
│       │   └── exporter.py              # Експорт telemetry.csv та summary.json
│       ├── visualization/
│       │   ├── hud.py                   # TrajectoryHUD (вектори, легенда, 2D-карта ENU + GT overlay)
│       │   └── viewer.py                # LiveDisplayViewer (клавіатура, headless-fallback) + SnapshotExporter
│       └── benchmark/
│           └── experiments.py           # 3 інженерні експерименти (remap, CLAHE+RANSAC, drift/latency)
└── tests/
    ├── test_calibration.py              # Тести RAW passthrough та точності LUT remap vs undistort
    ├── test_quality_gate.py             # Тести виявлення blur і спрацьовування CLAHE
    ├── test_odometry_synthetic.py       # Синтетичні тести RANSAC (30%+ аутлаєрів) та homography
    ├── test_visualization_and_live.py   # Тести HUD, GT overlay, SnapshotExporter, live-клавіш і headless
    └── test_agz_subset.py               # Інтеграційні тести на реальному датасеті AGZ_subset
```

---

## Встановлення

Вимоги: **Python 3.11+**.

```bash
# 1. Перейти в кореневу папку проєкту
cd vo-gnss-guard

# 2. Створити та активувати віртуальне середовище
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Встановити пакет у режимі розробки з dev-інструментами (pytest, ruff, mypy)
pip install -e ".[dev]"

# 4. Перевірити CLI
vo-guard --help
```

---

## Швидкий старт та CLI

Після встановлення доступна команда **`vo-guard`** із трьома підкомандами: `run`, `calibrate`, `benchmark`.

### 1. Запуск пайплайну на відео (`vo-guard run`)

```bash
# Базовий запуск із калібруванням, HUD-відео та експортом CSV/JSON
vo-guard run \
  --video path/to/flight.mp4 \
  --config configs/default.yaml \
  --calibration path/to/camera_calib.yaml \
  --output-dir outputs/flight_01

# Інтерактивний live-перегляд + автозбереження скріншотів критичних подій
vo-guard run \
  --video outputs/agz_subset/agz_mav_350.mp4 \
  --config configs/default.yaml \
  --calibration outputs/agz_subset/agz_camera_calib.yaml \
  --output-dir outputs/agz_subset/run_live \
  --show \
  --max-display-width 1440 \
  --max-display-height 860 \
  --snapshot-on-events \
  --snapshot-interval 50

# Чисте профілювання продуктивності без рендеру та запису відео
vo-guard run \
  --video path/to/flight.mp4 \
  --output-dir outputs/perf_test \
  --no-video

# Перевірка замкненого маршруту з розрахунком closure drift
vo-guard run \
  --video path/to/closed_loop.mp4 \
  --closed-loop
```

#### Усі прапорці `vo-guard run`

| Прапорець | Тип | Опис |
|---|---|---|
| `--video` *(обов'язковий)* | `Path` | Шлях до вхідного відеофайлу |
| `--config` | `Path` | Шлях до YAML-конфігурації (інакше дефолтний `PipelineConfig`) |
| `--calibration` | `Path` | Перевизначити файл калібрування камери (`.yaml` або `.json`) |
| `--output-dir` | `Path` | Каталог збереження `vo_hud.mp4`, `telemetry.csv`, `summary.json`, `snapshots/` |
| `--max-frames` | `int` | Обмежити кількість кадрів для обробки |
| `--closed-loop` | `bool` | Обчислити помилку замикання петлі (`closure_drift_m`, `closure_drift_pct`) |
| `--no-video` | `bool` | Вимкнути запис `vo_hud.mp4` (якщо передано `--show` або `--snapshot-*`, рендер HUD зберігається) |
| `--show` | `bool` | Увімкнути інтерактивне live-вікно HUD (із безпечним headless-fallback) |
| `--max-display-width` | `int` | Максимальна ширина live-вікна у пікселях (дефолт `1440`) |
| `--max-display-height` | `int` | Максимальна висота live-вікна у пікселях (дефолт `860`) |
| `--snapshot-interval` | `int` | Автозбереження HUD-кадру кожні `N` кадрів у `snapshots/` |
| `--snapshot-on-events` | `bool` | Автозбереження HUD при `DEGRADED_BLUR`, `RANSAC_FAILED`, `LOW_FEATURES` |
| `-v`, `--verbose` | `bool` | Розширене логування (`DEBUG`) |

### 2. Калібрування камери по шахівниці (`vo-guard calibrate`)

```bash
vo-guard calibrate \
  --images-dir "data/ex_1/AGZ_subset/MAV Images Calib" \
  --output configs/camera_calib.yaml \
  --cols 8 \
  --rows 6 \
  --square-size-m 0.025
```

> **Примітка:** `--cols` та `--rows` задають кількість **внутрішніх** кутів шахівниці (наприклад, для дошки 9×7 клітинок це `--cols 8 --rows 6`).

### 3. Запуск інженерних бенчмарків (`vo-guard benchmark`)

```bash
vo-guard benchmark --output outputs/benchmarks.json
```

Виконує 3 відтворювані експерименти (LUT `remap` vs `undistort`, абляція `CLAHE + RANSAC` проти базового оптичного потоку, замкнений маршрут + пофазний профіль затримок) і зберігає звіт у JSON.

---

## Інтерактивний Live-HUD та керування

При запуску з `--show` (або `output.show_live: true`) відкривається масштабоване live-вікно HUD:
- **Ліва частина**: кадр з андисторсією, кольоровими векторами оптичного потоку (**зелений** — inliers RANSAC, **червоний** — відхилені outliers), карткою телеметрії (номер кадру, статус, режим калібрування, `X/Y/Yaw/Dist`, відсоток inliers, статус CLAHE, метрики якості, затримки по етапах) та легендою. На кадрах `DEGRADED_BLUR` / `LOW_FEATURES` / `INITIALIZED` застарілі вектори автоматично придушуються й відображається статусний банер.
- **Права частина**: динамічна 2D-карта траєкторії в координатах **ENU (м)** із точкою `START`, поточною позицією, вектором курсу `yaw`, метричною шкалою та опційним накладанням **Ground Truth (GT)**.

### Гарячі клавіші

| Клавіша | Дія |
|---|---|
| `SPACE` | Пауза / відновлення відтворення (використовує `waitKey(50)` у паузі, не перевантажуючи CPU/GPU) |
| `s` або `p` | Зберегти поточний HUD-кадр у `<output_dir>/snapshots/` (працює і під час паузи) |
| `r` | Скинути візуальний 2D-трек у HUD без зміни внутрішньої пози одометрії |
| `q` або `ESC` | Коректно завершити цикл, звільнити ресурси та зберегти вже зібрані `telemetry.csv` і `summary.json` |

> **Headless-безпека:** у середовищах без дисплея (Docker, CI/CD, SSH) `LiveDisplayViewer` перехоплює помилку GUI, записує попередження в лог і безперебійно продовжує обробку відео та експорт артефактів.

---

## Використання через Python API

```python
from pathlib import Path
from vo_gnss_guard.calibration.calibrator import CameraCalibration
from vo_gnss_guard.config import PipelineConfig
from vo_gnss_guard.pipeline import VisualOdometryPipeline

# Опційно: конвертація стороннього .npz калібрування у формат проєкту
calib = CameraCalibration.from_npz(
    Path("data/ex_1/AGZ_subset/calibration_data.npz"),
    image_size=(1920, 1080),
)
calib_yaml = Path("outputs/camera_calib.yaml")
calib.save(calib_yaml)

# Налаштування пайплайну
cfg = PipelineConfig.from_yaml(Path("configs/default.yaml"))
cfg.calibration.calibration_file = calib_yaml
cfg.output.output_dir = Path("outputs/python_api_run")
cfg.output.snapshot_on_events = True
cfg.output.snapshot_interval = 50

# Опційне накладання 2D Ground-Truth траєкторії [(x_m, y_m), ...] на HUD-карту
gt_points = [(0.0, 0.0), (5.0, 0.0), (5.0, 10.0)]

pipeline = VisualOdometryPipeline(cfg, ground_truth_trail=gt_points)
summary = pipeline.run_video(Path("outputs/agz_subset/agz_mav_350.mp4"), show_live=False)

print(f"Valid: {summary.valid_motion_frames}/{summary.total_frames} | FPS: {summary.fps_mean:.1f}")
print(f"Final pose: ({summary.final_pose_x_m:.2f}m, {summary.final_pose_y_m:.2f}m, {summary.final_yaw_deg:.1f}°)")
```

---

## Конфігурація (`configs/default.yaml`)

Усі параметри валідуються через Pydantic v2 ([`PipelineConfig`](src/vo_gnss_guard/config.py)):

```yaml
calibration:
  calibration_file: null          # YAML/JSON із K та dist_coeffs; null = RAW_UNCALIBRATED
  alpha: 0.0                      # 0.0 = без чорних полів (рекомендовано для широкого кута), 1.0 = усі пікселі
  allow_uncalibrated: true

quality_gate:
  blur_threshold: 45.0            # Дисперсія Лапласіана нижче порога -> DEGRADED_BLUR
  low_contrast_std: 32.0          # STD яскравості нижче порога -> CLAHE
  low_brightness_mean: 65.0       # Сутінки -> CLAHE
  high_brightness_mean: 205.0     # Пересвітлення -> CLAHE
  clahe_clip_limit: 2.5
  clahe_tile_grid_size: [8, 8]
  force_clahe: false
  skip_critically_blurred: true

odometry:
  motion_model: "affine_partial"  # "affine_partial" (4 DoF) або "homography" (8 DoF)
  max_features: 240
  grid_rows: 4
  grid_cols: 4
  min_feature_distance: 15
  shi_tomasi_quality: 0.01
  replenish_threshold_ratio: 0.65
  lk_win_size: [21, 21]
  lk_max_level: 3
  fb_error_threshold_px: 1.5      # Поріг forward-backward перевірки (px)
  ransac_reproj_threshold: 2.5
  ransac_confidence: 0.99
  ransac_max_iters: 2000
  min_inliers: 12
  min_inlier_ratio: 0.30
  meters_per_pixel: 0.05          # Фолбек-масштаб, якщо altitude_m не задано
  altitude_m: null                # Якщо задано + є K -> GSD = altitude_m / f_avg

output:
  save_video: true
  render_hud: true
  show_live: false
  window_name: "VO-GNSS-Guard Live HUD"
  max_display_width: 1440
  max_display_height: 860
  snapshot_interval: null
  snapshot_on_events: false
  snapshot_format: "png"          # "png" або "jpg"
  output_dir: "outputs/run_default"
  export_csv: true
  export_json: true
```

### Вихідні артефакти запуску
- `telemetry.csv` — покадровий лог (23 колонки: поза, дельти в body-системі, статус, режим калібрування, blur/brightness/std, CLAHE, tracked/inliers/ratio, 5 таймінгів у мс).
- `summary.json` — агрегований звіт (`fps_mean`, `latency_stats_ms` з `mean/p50/p95/max`, `mean_inlier_ratio`, `clahe_activation_rate`, фінальна поза, пройдений шлях, опційний `closure_drift`).
- `vo_hud.mp4` — рендер HUD-відео (якщо `save_video: true`).
- `snapshots/` — збережені ключові/подієві/ручні HUD-скріншоти.

---

## Інженерні бенчмарки та перевірка на реальних даних

### 1. Вбудовані інженерні експерименти (`vo-guard benchmark`)

| Експеримент | Ключовий виміряний результат |
|---|---|
| **Exp 1: `cv2.remap (CV_16SC2)` vs `cv2.undistort`** *(1280×720, 200 ітерацій)* | `0.605 ms` проти `6.810 ms` на кадр (**прискорення 11.25×**; одноразова ініціалізація LUT — `0.81 ms`). |
| **Exp 2: Абляція RANSAC при ~28% рухомих аутлаєрів** | Похибка трансляції знижена з **`32.80 px`** (усереднений LK без RANSAC) до **`0.03 px`** (`100/199` inliers, `50.3%`). |
| **Exp 3: Замкнений маршрут та затримка** *(640×480, без HUD)* | **`384.02 FPS`** (`mean = 2.60 ms`, `p95 = 4.35 ms`; `pre = 1.00 ms`, `lk = 1.41 ms`, `ransac = 0.19 ms`). |

### 2. Перевірка на реальному датасеті ETH Zurich AGZ (`AGZ_subset`, 350 кадрів `1920×1080 @ 30 FPS`)

| Конфігурація запуску | Valid / Total | Mean FPS | Latency `mean / p95` | Mean Inlier Ratio |
|---|---:|---:|---:|---:|
| `CALIBRATED_REMAP` + HUD + `vo_hud.mp4` | 349 / 350 | **58.53** | `17.09 / 28.22 ms` | **97.5%** |
| `CALIBRATED_REMAP` (`--no-video`) | 349 / 350 | **77.62** | `12.88 / 23.91 ms` | **97.5%** |
| `RAW_UNCALIBRATED` (`--no-video`) | 349 / 350 | **87.48** | `11.43 / 13.29 ms` | **98.6%** |

> **Чесна інженерна примітка щодо `AGZ_subset`:** послідовність кадрів `1..350` у `AGZ_subset` знята фронтально-похилою камерою дрона під час вертикального зльоту біля фасадів будівель (`dz = +2.57 m`, 2D-зміщення лише `0.65 m` за `GroundTruthAGL.csv`), а не надирною камерою над плоскою поверхнею. Тест підтверджує високу стабільність трекінгу (`97.5%` inliers, `0` втрат трекінгу) і реальний час на Full HD (`58–77 FPS`), проте абсолютні метричні координати 2D-моделі є коректними саме для **надирної геометрії з відомим масштабом (GSD / висота AGL)**.

---

## Тестування та контроль якості

```bash
# Запуск усіх юніт- та інтеграційних тестів
pytest

# Статичний лінтинг
ruff check src tests
```

Поточний набір містить **17 тестів**, які охоплюють:
- [`tests/test_calibration.py`](tests/test_calibration.py) — `RAW_UNCALIBRATED` passthrough та еквівалентність `CV_16SC2 remap` і `cv2.undistort`.
- [`tests/test_quality_gate.py`](tests/test_quality_gate.py) — детекція критичного blur та автоматичне вмикання CLAHE.
- [`tests/test_odometry_synthetic.py`](tests/test_odometry_synthetic.py) — відновлення зсуву й повороту RANSAC за наявності >30% когерентних рухомих аутлаєрів та тест 8-DoF гомографії.
- [`tests/test_visualization_and_live.py`](tests/test_visualization_and_live.py) — рендер HUD, придушення застарілих векторів на `DEGRADED_BLUR`, накладання GT, `reset_trail`, пропорційне масштабування, `SnapshotExporter`, headless-fallback та повний сценарій клавіш (`s`, `r`, `SPACE`, `p`, `q`/`ESC`).
- [`tests/test_agz_subset.py`](tests/test_agz_subset.py) — інтеграційна перевірка конвертації `calibration_data.npz`, калібрування по шахівниці (`30/30`, `reproj_error = 0.32 px`) та повного end-to-end прогону (автоматично пропускається через `skipif`, якщо локальний датасет відсутній).

---

## Обмеження та Roadmap

### Відомі обмеження поточної версії (`v0.1.0`)
1. **2D планарне наближення**: поточна одометрія оптимізована для надирної (спрямованої вниз) камери над умовно плоскою поверхнею; для похилих/фронтальних камер із сильним 3D-паралаксом і змінним pitch/roll потрібна 6-DoF геометрія.
2. **Масштаб (Scale observability)**: монокулярна VO без висотоміра (LiDAR / барометр AGL / дальномір) або відомої висоти `altitude_m` оперує заданим `meters_per_pixel`.
3. **Точка центрування та GSD**: у `v0.1.0` центр обертання береться як `(w/2, h/2)`, а GSD обчислюється до побудови `new_k` (при `alpha = 0.0` різниця мінімальна, але при `alpha > 0` або зміні розширення доцільно синхронізувати обидва параметри з `new_k`).
4. **Накопичення дрейфу**: як і будь-який чистий dead-reckoning без замикання петель (loop closure) або IMU, траєкторія накопичує кутовий і масштабний дрейф на довгих дистанціях.

### План розвитку (Roadmap)
- [ ] **6-DoF Monocular VO** (Essential Matrix / `recoverPose` + PnP) для фронтальних і похилих камер зі складним 3D-паралаксом.
- [ ] **IMU + Rangefinder Fusion (EKF / VIO)** — компенсація pitch/roll та динамічний розрахунок масштабу AGL у реальному часі.
- [ ] **Пряма підтримка директорій кадрів та RTSP/вебкамер у CLI** (`vo-guard run --source ...`).
- [ ] **Адаптивний вибір головної точки `(cx, cy)` і фокусної відстані з `new_k`** після ініціалізації LUT.
- [ ] **Visual Loop Closure / Map Alignment** (DBoW / дескриптори ключових кадрів) для обнулення дрейфу на довгих маршрутах.
