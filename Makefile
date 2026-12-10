CONFIG ?= baseline
CONCURRENCY ?= 4
BASE_URL ?= http://localhost:8088
UV_CACHE_DIR ?= /tmp/nimbusdesk-uv-cache
export UV_CACHE_DIR

.PHONY: help up health seed test eval retrieval-eval load down clean

help: ## Показать список команд Makefile
	@grep -E '^[a-zA-Z_-]+:.*## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

up: ## Установить зависимости, собрать и запустить сервисы, загрузить данные
	@test -f .env || (echo "Copy .env.example to .env and set local tokens/password first" && exit 1)
	uv sync --frozen
	uv run --python 3.13 python -c 'from nimbusdesk.embeddings import passage_vector; passage_vector("NimbusDesk setup")'
	docker compose up --build -d
	curl --retry 60 --retry-delay 2 --retry-connrefused --retry-all-errors --fail --silent --show-error $(BASE_URL)/health
	@echo
	docker compose exec agent python -m nimbusdesk.seed

health: ## Проверить состояние сервиса и доступность LLM
	curl --fail --silent --show-error $(BASE_URL)/health
	@echo
	curl --fail --silent --show-error $(BASE_URL)/health/llm
	@echo

seed: ## Идемпотентно загрузить документы и начальные данные
	docker compose exec agent python -m nimbusdesk.seed

test: ## Запустить автотесты
	uv run --python 3.13 pytest -q

eval: ## Выполнить оценку ответов агента; задайте CONFIG=baseline или candidate
	AGENT_CONFIG=$(CONFIG) docker compose up -d --force-recreate agent
	curl --retry 60 --retry-delay 2 --retry-connrefused --retry-all-errors --fail --silent --show-error $(BASE_URL)/health
	@echo
	BASE_URL=$(BASE_URL) AGENT_CONFIG=$(CONFIG) uv run --python 3.13 python -m tools.evaluate --config $(CONFIG)

retrieval-eval: ## Сравнить retrieval без вызовов LLM; задайте CONFIG=baseline или candidate
	docker compose exec agent python -m tools.retrieval_eval --config $(CONFIG)

load: ## Выполнить нагрузочный тест; задайте CONFIG и CONCURRENCY
	AGENT_CONFIG=$(CONFIG) docker compose up -d --force-recreate agent
	curl --retry 60 --retry-delay 2 --retry-connrefused --retry-all-errors --fail --silent --show-error $(BASE_URL)/health
	@echo
	BASE_URL=$(BASE_URL) AGENT_CONFIG=$(CONFIG) uv run --python 3.13 python -m tools.load_test --config $(CONFIG) --concurrency $(CONCURRENCY)

down: ## Остановить сервисы, сохранив данные в volumes
	docker compose down

clean: ## Остановить сервисы и удалить volumes со всеми данными проекта
	@echo "This removes only compose volumes for this project: PostgreSQL conversations/tickets/memory and Qdrant indexes."
	docker compose down --volumes --remove-orphans
