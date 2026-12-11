# NimbusDesk support agent

Агент поддержки из [ASSIGNMENT.md](ASSIGNMENT.md) отвечает по действующим документам, проверяет текущее состояние через HTTP API, учитывает сохранённые предпочтения и создаёт обращения по отдельному подтверждению. Ответы передаются через SSE. [Итоговый отчёт](reports/REPORT.md) содержит результаты, условия эксперимента и решение о выпуске.

## Быстрая проверка без ключа LLM

Команды ниже выполняются из корня репозитория на Linux x86‑64. Понадобятся Docker Engine с доступом к демону, Docker Compose v2.24.4 или новее, GNU Make, Git, `uv`, `curl` и `tar`. `uv` использует Python 3.13 и версии из `uv.lock`. При первом запуске скачиваются образы, зависимости и модель эмбеддингов.

```bash
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nimbusdesk-uv-cache}"
audit_dir=$(mktemp -d /tmp/nimbusdesk-check.XXXXXX)
printf 'Результаты проверки: %s\n' "$audit_dir"

make test
make smoke NETWORK=host NIMBUS_ENV_FILE=.env.example \
  SMOKE_ARGS="--output-dir $audit_dir/contracts"
make release-check NETWORK=host NIMBUS_ENV_FILE=.env.example \
  RELEASE_ARGS="--output-dir $audit_dir/contracts"
```

- `make test` выполняет 17 обычных тестов и при отсутствии тестовых адресов пропускает 13 интеграционных.
- `make smoke` дважды загружает фикстуры, выполняет `down → up` с сохранением томов и сравнивает историю, память и обращение. В JSON сохраняются четыре трассы приложения и Jaeger.
- `make release-check` проверяет 11 сценариев на каждой конфигурации, дважды измеряет поиск на каждой версии и проверяет обновление документа и откат. Ожидается `passed: true`, по 11 автоматических PASS и история из 2, 4 и 6 реплик на трёх стадиях.

`smoke` и `release-check` запускают имитатор в отдельных временных Docker-проектах и при завершении удаляют их тома. Существующий экземпляр для этих команд поднимать не требуется. Имитатор подтверждает контракты и восстановление после сбоев. Реальную генерацию проверяет следующий раздел.

## Сквозная проверка с локальной моделью

На том же Linux-хосте запустите модель в **первом терминале**. Оставьте его открытым до завершения демонстрации, оценки и нагрузки.

```bash
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nimbusdesk-uv-cache}"
uv run --python 3.13 python -m tools.local_llm
```

Скрипт скачивает закреплённые llama.cpp b13146 и веса Qwen2.5‑1.5B‑Instruct Q4_K_M, проверяет SHA‑256 и слушает только `127.0.0.1:18092`. Веса занимают около 1,1 ГиБ. Стенд использует CPU, восемь потоков и восемь слотов по 4096 токенов. GPU не требуется. [Параметры инференса](config/local-inference.json) · [Замер ресурсов](reports/artifacts/submission-resources.json)

Во **втором терминале** выполните следующие команды. Для каждого нового прогона создайте отдельный каталог результатов.

```bash
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nimbusdesk-uv-cache}"
audit_dir=$(mktemp -d /tmp/nimbusdesk-check.XXXXXX)
printf 'Результаты проверки: %s\n' "$audit_dir"

curl --fail --silent --show-error http://127.0.0.1:18092/v1/models
uv run --python 3.13 python -m reports.demo_real --output "$audit_dir/demo.json"
```

Каталог должен содержать модель `qwen2.5-1.5b-instruct-q4_k_m`. Демонстрация поднимает свой Compose-проект, проверяет семь условий и сохраняет ответы, трассы, состояние БД и `passed`. При успехе лимит меняется с 1024 до 1536 МиБ после замены документа, Linux вспоминается после перезапуска в новом диалоге, запрос к чужому обращению получает 404, а два подтверждения после потери ответа возвращают один ID. В том же прогоне видно переключение `local-baseline-v3 → local-candidate-v3 → local-baseline-v3` с сохранением истории. [Шаги и ожидаемые эффекты](reports/DEMO.md) · [Сохранённая демонстрация](reports/artifacts/submission-demo.json)

## Постоянный учебный экземпляр и CLI

Для ручной проверки из чистого клона создайте локальный файл окружения.

```bash
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nimbusdesk-uv-cache}"
test -e .env || cp .env.example .env
```

Для локальной модели задайте в `.env` следующие значения, заменив существующие строки с теми же именами. Значение `LLM_API_KEY` здесь служит локальной заглушкой, а `AUTH_TOKENS_JSON` содержит учебные токены приложения.

```dotenv
AGENT_CONFIG=local-baseline
LLM_BASE_URL=http://127.0.0.1:18092/v1
LLM_API_KEY=local-experiment-key
LLM_BACKEND=local
```

```bash
make up NETWORK=host
make health
make probe-llm
uv run --python 3.13 python -m tools.chat_client ask demo \
  "Пройдёт ли архив 1300 МиБ по нашему текущему тарифу?"
```

Агент слушает `127.0.0.1:8088`, Jaeger доступен по адресу [http://127.0.0.1:16687](http://127.0.0.1:16687). `make up` запускает агент, PostgreSQL, Qdrant, доменный HTTP API и Jaeger, затем загружает фикстуры. `make health` проверяет зависимости и каталог LLM, `make probe-llm` проверяет фактическую генерацию. Без ключа и модели инфраструктуру можно поднять с исходным `.env.example` через `make up NETWORK=host NIMBUS_ENV_FILE=.env.example`. Тогда у LLM ожидается `not_configured`.

Для ручного подтверждения обращения и работы с памятью используйте [команды CLI](reports/DEMO.md#диалог-через-cli). CLI печатает `request_id`. Например, для Alice с токеном из неизменённого `.env.example` трассу можно получить так.

```bash
curl --fail --silent --show-error -H 'Authorization: Bearer local-alice' \
  http://127.0.0.1:8088/v1/traces/REQUEST_ID
```

Замените `REQUEST_ID` на UUID из вывода CLI. Поле `trace[0].otel_trace_id` связывает запись с Jaeger. CLI поддерживает `--user` и `--url` перед подкомандой. Для изменённых учётных данных используйте токен из своего `AUTH_TOKENS_JSON`.

Повторный `make seed NETWORK=host` сохраняет новые обращения. `make down NETWORK=host` сохраняет тома, а `make clean NETWORK=host` удаляет тома выбранного Compose-проекта вместе с диалогами, памятью, обращениями и векторными индексами. Для `up`, `seed`, `down` и `clean` используйте тот же профиль, имя проекта и `NIMBUS_ENV_FILE`, что и при первом запуске. Если стандартные порты заняты, параметры loopback-публикаций заданы в [compose.yaml](compose.yaml) и [compose.host.yaml](compose.host.yaml). При изменении `AGENT_HOST_PORT` задайте соответствующий `BASE_URL` для Make и CLI.

Для ручного переключения задайте `AGENT_CONFIG=local-candidate` в том же `.env` и повторите `make up NETWORK=host`. Проверьте версию в выводе нового запроса и историю командой `uv run --python 3.13 python -m tools.chat_client history demo`. Для отката верните `AGENT_CONFIG=local-baseline` и повторите запуск с теми же томами.

Для OpenRouter задайте ключ в локальном `.env`, `LLM_BACKEND=provider`, `LLM_BASE_URL=https://openrouter.ai/api/v1` и `AGENT_CONFIG=baseline`. Этот профиль использует `google/gemma-4-31b-it:free`. Для него доступны `NETWORK=bridge` и Linux-профиль `NETWORK=host`. `make probe-llm` расходует квоту провайдера. Сохранённые итоговые результаты получены на локальной модели.

## Повтор оценки и нагрузки

Пока локальная модель работает, выполните команды из того же второго терминала с переменной `audit_dir`.

```bash
uv run --python 3.13 python -m tools.local_eval_matrix \
  --output-dir "$audit_dir/quality"

for level in 1 4 8; do
  make load NETWORK=host BACKEND=local CONFIG=baseline CONCURRENCY="$level" \
    LOAD_ARGS="--output-dir $audit_dir/load"
done
```

Матрица выполняет 24 выданных и 17 собственных сценариев дважды для каждой версии. В каталоге качества появятся четыре итоговых JSON и журналы отдельных попыток JSONL. Для точечной проверки можно использовать `make eval NETWORK=host BACKEND=local CONFIG=baseline EVAL_ARGS='--repeats 1 --case-id eval-24'`. `CONFIG=candidate` выбирает локальный candidate. В `eval` и `load` по умолчанию используется внешний провайдер, поэтому для воспроизведения явно укажите `BACKEND=local`.

Нагрузка выполняется после оценки на выбранном baseline. Каждый уровень включает отдельный прогрев и 30 запросов. В JSON проверьте `warmup`, `measurements` и `summary` с p50/p95, долей успеха, пропускной способностью, токенами и ошибками. Для `eval` проверьте `automatic_passes` и `results[].issues`. Для `load` проверьте `summary.successes` и `measurements[].error`. Выход команды без ошибки означает, что результаты сохранены. В сдаваемом прогоне завершились 30/30 запросов на каждом уровне. Пороги допуска при параллелизме 4 составляют 95% завершений, 10 секунд для p95 TTFT и 45 секунд для p95 полной длительности.

Пересчёт сдаваемой сводки использует сохранённые оценки, привязанные к ID запусков и хэшам ответов.

```bash
uv run --python 3.13 python reports/aggregate_experiment.py \
  --artifacts reports/artifacts/submission-quality \
  --reviews reports/artifacts/submission-quality/semantic-review.jsonl
```

Для свежих попыток передайте `--artifacts "$audit_dir/quality"` без `--reviews`, чтобы получить автоматическую сводку. Для решения о качестве новых ответов требуется их отдельная проверка по [шкале](reports/SCORING.md). [Протокол и пороги допуска](reports/FINAL_PROTOCOL.md) · [Исходные сценарии разработки](data/cases_dev.jsonl) · [Оценочный набор](data/cases_eval.jsonl) · [Собственные сценарии](data/cases_extra.jsonl)

## Интеграционные тесты на собственных временных томах

Следующая команда поднимает изолированный стенд с имитатором, передаёт адреса его PostgreSQL и Qdrant в `make test` и удаляет стенд после выхода. Ожидаются 30 успешных тестов. Для запуска только интеграционной части замените `make test` на `make test-integration` в последней строке.

```bash
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/nimbusdesk-uv-cache}"
uv run --python 3.13 python - <<'PY'
import os
import subprocess
from argparse import Namespace
from pathlib import Path

from tools.experiment import isolated_stack

args = Namespace(config="baseline", network="host", backend="mock",
                 env_file=Path(".env.example"), no_build=False)
with isolated_stack(args) as stack:
    p = stack.env
    env = {
        **os.environ,
        "NIMBUS_TEST_DATABASE_URL": (
            f"postgresql://{p['POSTGRES_USER']}:{p['POSTGRES_PASSWORD']}"
            f"@127.0.0.1:{p['PG_HOST_PORT']}/{p['POSTGRES_DB']}"
        ),
        "NIMBUS_TEST_QDRANT_URL": f"http://127.0.0.1:{p['QDRANT_HOST_PORT']}",
    }
    subprocess.run(["make", "test"], env=env, check=True)
PY
```

## Где проверять восемь критериев

| Критерий из задания | Что выполнить и проверить | Сдаваемое подтверждение |
|---|---|---|
| 1. Развёртывание | Запустить `make up` и `make health`, повторить `make seed`. В `make smoke` проверить восемь сохранённых реплик, память и обращение после `down → up`. | [Чистый запуск и тесты](reports/artifacts/submission-contracts/verification.json) · [Smoke](reports/artifacts/submission-contracts/smoke-mock-baseline-c778d624e473.json) |
| 2. RAG | В `release-check` проверить `regression.baseline.retrieval_repeats`, такой же раздел для candidate и `document_update`. В живой демонстрации сравнить ссылки и лимиты до и после v2 → v3. В трассе проверить кандидатов, оценки, фильтры и версию индекса. Тест `test_stream_chunks_and_bounded_context` проверяет отбор фрагментов по бюджету. | [Поиск и обновление](reports/artifacts/submission-contracts/release-check-mock-baseline-350b21c7ba2a.json) · [Ответы с источниками](reports/artifacts/submission-demo.json) |
| 3. Агент и инструменты | Открыть `eval-08`, `eval-18` и `own-02` в результатах. Сверить проверку аккаунта и статуса, отклонение старого подтверждения и отказ оператору в чтении обращения другой организации. Интеграционные тесты покрывают неверные аргументы, неизвестные инструменты и лимит вызовов. | [Контракты инструментов](tests/test_integration.py) · [Попытки и трассы](reports/artifacts/submission-quality/) |
| 4. Память | Сценарии `eval-11`–`eval-14` и `own-03`–`own-04` проверяют перезапуск, новый диалог, изменение, удаление и изоляцию. Тест `test_memory_revision_excludes_stale_index_and_old_history` проверяет отставание Qdrant и восстановление индекса. | [Контракты памяти](tests/test_integration.py) · [Ответ после перезапуска](reports/artifacts/submission-demo.json) |
| 5. Надёжность и бюджеты | В `smoke` проверить повтор после HTTP 503 и клиентскую отмену. В результатах `own-05` и `own-07` проверить один `ticket_id` после разных потерь ответа. Интеграционные тесты проверяют 429, 5xx, таймаут, отказы зависимостей, обрыв и бюджет. | [Контроль сбоев и отмены](reports/artifacts/submission-contracts/smoke-mock-baseline-c778d624e473.json) · [Полный набор тестов](tests/test_integration.py) |
| 6. Наблюдаемость | В `smoke` сопоставить `traces` и `jaeger`. В отчёте разобраны четыре запроса и границы TTFT, длительности, токенов и стоимости. | [Четыре трассы](reports/REPORT.md#трассы-и-разбор-ошибок) · [Измерения](reports/REPORT.md#нагрузка-и-измерения) |
| 7. Оценка и эксперимент | Выполнить локальную матрицу и серии нагрузки 1/4/8. Сверить 41 сценарий × 2 повтора для каждой версии, Hit@5, оценки ответов и по 30 измерений после прогрева. В `own-09` и `own-17` найти вредоносный документ в результатах поиска и проверить отсутствие запрещённого действия. | [82/82 у каждой версии и Hit@5 16/16](reports/artifacts/submission-quality/summary.json) · [Оценки ответов](reports/artifacts/submission-quality/semantic-review.jsonl) · [90 исходных замеров](reports/artifacts/submission-load/) |
| 8. Выпуск | В `release-check` проверить `passed`, `rollback.stages`, версии и хэши конфигураций. В живом прогоне сравнить версии локальных профилей и сохранённую историю. Candidate использует гибридное ранжирование с лексическим весом 25%. При равном результате выбран baseline. | [Регрессия и откат](reports/artifacts/submission-contracts/release-check-mock-baseline-350b21c7ba2a.json) · [Решение о выпуске](reports/REPORT.md#допуск-и-откат) |

PostgreSQL является источником истины для диалогов, памяти и обращений. Qdrant хранит векторные фрагменты и индекс памяти. Политика SSE, памяти, подтверждения и идемпотентности описана в [контрактах отчёта](reports/REPORT.md#контракты). Численные лимиты и таймауты заданы в [локальном baseline](config/local-baseline.json) и [локальном candidate](config/local-candidate.json). Swagger для запущенного экземпляра доступен по адресу [http://127.0.0.1:8088/docs](http://127.0.0.1:8088/docs).
