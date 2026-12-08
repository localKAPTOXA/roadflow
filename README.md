# Roadflow

Модуль анализа записей дорожных камер для курсовой работы.
Требования: [ТЗ](ТЗ_курсовая_видеоаналитика_дорожного_движения.md).

## Текущий статус

Реализованы блоки 1–2: каркас Python, конфигурации и контракты, диагностика,
журналы запусков, аудит источников, timestamp-aware reader и извлечение кадров.
Работают inspect-video, read-video и extract-frames. Модели, трекинг, аналитика
и webhook пока не реализованы; analyze и deliver отсутствуют.

Видео: [инструкция и политики](docs/video.md), [аудит источников](docs/data_sources_audit.md),
[протокол блока 2](docs/block2_validation.md).

## Быстрый старт

Нужны Git и [uv](https://docs.astral.sh/uv/getting-started/installation/).
Используется Python 3.11; uv может загрузить его автоматически.

```bash
git clone --branch codex/block-2-video-reader https://github.com/localKAPTOXA/roadflow.git
cd roadflow
uv sync --locked
uv run --locked python -m traffic_vision --help
uv run --locked python -m traffic_vision doctor
uv run --locked python -m traffic_vision validate-config --config configs/cameras/example.yaml
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Базовая установка не требует GPU, видео и весов. Пример YAML проходит проверку
структуры. Ресурсы `data/example.mp4` и `models/vehicle-baseline.pt` нужно получить
отдельно; они пока не предоставляются. После их получения:

```bash
uv run --locked python -m traffic_vision validate-config \
  --config configs/cameras/example.yaml --check-resources --record-run
```

Без `--check-resources` проверяется структура, с ним — также существование файлов.
Декодирование видео и совместимость весов эта команда пока не проверяет.
`--record-run` сохраняет результат проверки в `outputs/<run_id>/`.
Пути в YAML разрешаются относительно самого YAML, включая выходные пути.

## Дополнительные зависимости

```bash
uv sync --locked --extra vision --extra ann
uv run --locked python -m traffic_vision doctor --check-ml
```

`vision`: NumPy, OpenCV, PyAV. `ann`: PyTorch, Ultralytics.
`receiver`: HTTPX, FastAPI, Uvicorn для будущей доставки.
Наличие зависимостей не означает реализацию соответствующих функций.
ML-проверка импортирует библиотеки, проверяет доступность ускорителей и не скачивает веса.
На Intel Mac ожидается CPU; реальное время не гарантируется.
FFmpeg/ffprobe устанавливаются отдельно для своей платформы.
На этом Intel Mac установлены готовые 9.1-tessus; детали в [инструкции](docs/video.md).
Проверка видеоокружения: `uv run --locked python -m traffic_vision doctor --check-video`.
SpikeYOLO требует отдельного окружения — см. [облачный запуск](docs/cloud.md).

## Структура и соглашения

- [Архитектура и ограничения](docs/architecture.md)
- [Форматы данных и интерфейсы](docs/contracts.md)
- [Облако и SpikeYOLO](docs/cloud.md)
- [Данные](data/README.md) и [модели](models/README.md)
- [Результаты запусков](outputs/README.md)
- [Проверка блока 1](docs/block1_validation.md)

Основная логика находится в `src/traffic_vision`; `video` содержит reader и CLI.
Каталоги `detection`,
`tracking`, `geometry`, `analytics`, `events`, `delivery`, `visualization`
зарезервированы под следующие блоки.

## Секреты и результаты

Токены задаются через окружение: имя переменной находится в `delivery.token_env`.
`.env.example` показывает названия; автоматического чтения `.env` нет.
Не добавляйте токены в YAML. URL доставки не допускает credentials, query и fragment.
Удалённая доставка требует HTTPS; локальная — HTTP на loopback.
Внешняя отправка в текущем блоке отсутствует.
Большие видео, веса, журналы и локальные окружения исключены из Git.

## Следующий блок

Пилот предобученных детекторов ANN и отдельная проверка воспроизводимости SpikeYOLO.
Текущий десятисекундный пилот не заменяет будущий размеченный корпус заторов/происшествий.
