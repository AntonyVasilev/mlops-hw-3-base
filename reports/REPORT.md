# NimbusDesk: статус запуска и эксперимента

Актуализировано 2026-12-10. Модель конфигураций v2 — `google/gemma-4-31b-it:free` на OpenRouter; модель подтверждает function calling и имеет нулевую цену. Embedding: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, FastEmbed, 384 измерения. Наличие `LLM_API_KEY` проверено без чтения значения.

## Запуск

Docker bridge-сеть не имела исходящего маршрута к OpenRouter. Для запуска применён временный loopback-only override из `/tmp/nimbusdesk-compose-host-network.yaml`: агент работает в host network, API слушает только `127.0.0.1:8088`, зависимости доступны через loopback-порты. Override не включён в Compose по умолчанию.

С этим режимом Compose поднялся, повторный seed сохранил состояние, `/health` вернул `ok` для Postgres, Qdrant, domain API, Jaeger и LLM. `/health/llm` вернул `available` до исчерпания квоты.

## Выбор модели и результаты запросов

Первый baseline-прогон использовал прежний `openrouter/free`. Получено **11/80 PASS**. Этот прогон помечен как исследовательский и не используется для допуска: router иногда выбирал `Toolcall (free)`, который не генерирует текст, а тогдашняя версия evaluator не проверяла `required_tools` в ветке обычного сообщения. Исправление evaluator уже внесено; необработанный результат сохранён для аудита: [JSON](artifacts/eval-baseline-20261210T070056Z.json), [summary](artifacts/summary-baseline-20261210T070056Z.json).

После фиксации модели на `google/gemma-4-31b-it:free` ограниченный smoke `eval-09` получил HTTP 429; результат: [JSON](artifacts/eval-baseline-20261210T070431Z.json). OpenRouter сообщает для этого ключа free-tier. Бесплатные модели ограничены 50 запросами в день и 20 в минуту; превышение возвращает 429, включая неудачные попытки. Дополнительные baseline/candidate прогоны и 30-запросные нагрузки 1/4/8 остановлены, поскольку они сейчас гарантированно не дадут валидных измерений. Они не запускались на платной модели.

## Retrieval-only comparison v2

Без LLM выполнено одинаковое сравнение baseline/candidate на 27 запросах, top-k=5, index `69820e08330a`:

| Метрика | Baseline v2 | Candidate v2 |
|---|---:|---:|
| Recall требуемых источников | 9/9 (100%) | 9/9 (100%) |
| Recall документов сценария | 2/2 (100%) | 2/2 (100%) |
| Нарушения доступа/версий | 0 | 0 |

Сырые данные: [baseline](artifacts/retrieval-baseline-20261210T070737Z.json), [candidate](artifacts/retrieval-candidate-20261210T070740Z.json). Это не измеряет качество ответов модели.

## Версии и критерии

`baseline-v2` использует dense retrieval, `candidate-v2` — hybrid dense/lexical retrieval. Модель, prompt и лимиты одинаковы. Гипотеза: лексическое ранжирование лучше поднимает термины NimbusDesk. Выпуск candidate требует нулевых нарушений доступа и идемпотентности, а также отсутствия регрессии полного успеха более чем на 2 процентных пункта.

Ручная оценка ответов описана в [SCORING.md](SCORING.md). Выполнить её можно после восстановления квоты; минимум 12 ответов и разногласия должны быть сохранены рядом с eval JSON.

## Проверки кода

После последних правок прошли `make test` (9 тестов), ruff, `compileall`, `tools.validate_data` (27 документов, 22 актуальных, 4 пользователя, 48 выданных сценариев), `docker compose config --quiet` и `git diff --check`.

Чтобы повторить модельные прогоны после восстановления бесплатной квоты, поднимите Compose с сетевым доступом агента к OpenRouter, затем запустите:

```bash
make eval CONFIG=baseline
make eval CONFIG=candidate
make load CONFIG=candidate CONCURRENCY=1
make load CONFIG=candidate CONCURRENCY=4
make load CONFIG=candidate CONCURRENCY=8
```

Пока нет сравнимых генеративных результатов v2, решение о выпуске candidate — **не принимать**.
