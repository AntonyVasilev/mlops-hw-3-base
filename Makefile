CONFIG ?= baseline
CONCURRENCY ?= 4
BASE_URL ?= http://localhost:8088
UV_CACHE_DIR ?= /tmp/nimbusdesk-uv-cache
export UV_CACHE_DIR

NETWORK ?= bridge
BACKEND ?= provider
NIMBUS_ENV_FILE ?= .env
FASTEMBED_CACHE_DIR ?= /tmp/fastembed_cache
export NIMBUS_ENV_FILE FASTEMBED_CACHE_DIR
COMPOSE = docker compose --env-file $(NIMBUS_ENV_FILE) -f compose.yaml $(if $(filter host,$(NETWORK)),-f compose.host.yaml)
EXPERIMENT = uv run --python 3.13 python -m tools.experiment
EXPERIMENT_OPTIONS = --config $(CONFIG) --network $(NETWORK) --env-file $(NIMBUS_ENV_FILE)

.PHONY: help up health probe-llm seed test test-integration eval retrieval-eval load smoke release-check down clean

help: ## Показать список команд Makefile
	@grep -E '^[a-zA-Z_-]+:.*## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

up: ## Установить зависимости, собрать и запустить сервисы, загрузить данные
	@test -f "$(NIMBUS_ENV_FILE)" || (echo "Copy .env.example to .env and set local tokens/password first" && exit 1)
	uv sync --frozen
	FASTEMBED_CACHE_PATH="$(FASTEMBED_CACHE_DIR)" uv run --python 3.13 python -c 'from nimbusdesk.embeddings import passage_vector; passage_vector("NimbusDesk setup")'
	$(COMPOSE) up --build -d
	curl --retry 60 --retry-delay 2 --retry-connrefused --retry-all-errors --fail --silent --show-error $(BASE_URL)/health
	@echo
	$(COMPOSE) exec -T agent python -m nimbusdesk.seed

health: ## Проверить состояние сервиса и доступность LLM
	curl --fail --silent --show-error $(BASE_URL)/health
	@echo
	curl --fail --silent --show-error $(BASE_URL)/health/llm
	@echo

seed: ## Идемпотентно загрузить документы и начальные данные
	$(COMPOSE) exec -T agent python -m nimbusdesk.seed

test: ## Запустить автотесты
	uv run --python 3.13 pytest -q

test-integration: ## Проверить контракты с тестовыми PostgreSQL и Qdrant, без внешнего LLM
	@test -n "$$NIMBUS_TEST_DATABASE_URL" -a -n "$$NIMBUS_TEST_QDRANT_URL" || (echo "Set NIMBUS_TEST_DATABASE_URL and NIMBUS_TEST_QDRANT_URL" && exit 1)
	uv run --python 3.13 pytest -q -m integration

eval: ## Оценить выбранную версию в независимом Compose-проекте
	$(EXPERIMENT) eval $(EXPERIMENT_OPTIONS) --backend $(BACKEND) $(EVAL_ARGS)

retrieval-eval: ## Сравнить retrieval без вызовов LLM
	$(COMPOSE) exec -T agent python -m tools.retrieval_eval --config $(CONFIG)

load: ## Измерить нагрузку в независимом Compose-проекте
	$(EXPERIMENT) load $(EXPERIMENT_OPTIONS) --backend $(BACKEND) --concurrency $(CONCURRENCY) $(LOAD_ARGS)

smoke: ## Проверить запуск, сбои и сохранность состояния с локальным имитатором
	$(EXPERIMENT) smoke $(EXPERIMENT_OPTIONS) $(SMOKE_ARGS)

release-check: test ## Проверить контракты обеих версий и откат с имитатором
	$(EXPERIMENT) release-check $(EXPERIMENT_OPTIONS) $(RELEASE_ARGS)

probe-llm: ## Выполнить один небольшой запрос к настроенной модели
	curl --fail --silent --show-error '$(BASE_URL)/health/llm?probe=true'
	@echo

down: ## Остановить сервисы, сохранив данные в volumes
	$(COMPOSE) down

clean: ## Остановить сервисы и удалить volumes со всеми данными проекта
	@echo "This removes only compose volumes for this project: PostgreSQL conversations/tickets/memory and Qdrant indexes."
	$(COMPOSE) down --volumes --remove-orphans
