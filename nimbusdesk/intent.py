"""Server-side routing for requests that require verified NimbusDesk state."""

import re
from dataclasses import dataclass

from nimbusdesk.grounding import search_query


REFERENCE = re.compile(r"\b[A-Z][A-Z0-9]{1,15}-\d{2,}\b", re.IGNORECASE)
TICKET = re.compile(r"\bT\d+\b", re.IGNORECASE)
ACTION = re.compile(r"обращен|тикет|заявк|ticket|support request")
PREPARE = re.compile(r"подготов|состав|созда|отправ|оформи|откро|заведи|draft|open|create|file")
EDIT = re.compile(
    r"измени|изменить|поменяй|исправ|уточни|обнови|поправ|перепиш|замени|"
    r"отредакт|внеси правк|добавь|revise|edit|amend|change"
)
EDIT_TARGET = re.compile(r"предложен|описани|заголов|текст|приоритет|тем[ау]|черновик|description|subject|priority|draft")
MEMORY = re.compile(r"вспомни|запомн|сохранил|просил|предпочита|remember|recall|preference")
PLAN = re.compile(r"тариф|подписк|план\b|\bplan\b|subscription")
CURRENT = re.compile(r"сейчас|текущ|фактич|работает|сбой|инцидент|авари|проблем|недоступ|status|outage|down|currently")
OUR = re.compile(r"\b(наш\w*|мо[йяиеюё]\w*|нас|у меня|our|my)\b")
UNRELEASED_DATE = re.compile(r"точн\w* дат|когда выйдет|когда появится|exact date|release date")
POLICY = re.compile(
    r"лимит|квот|хран|верси|корзин|публичн|ссылк|правил|политик|эскалац|"
    r"linux|\broot\b|\btls\b|saml|sso|retry-after|\b429\b|\b[мгки]+иб\b|"
    r"экспорт|оплат|безопасност|мобильн|требован|права|документ|"
    r"limit|quota|retention|policy|versions?|billing|export|public link|docs"
)


@dataclass(frozen=True)
class Intent:
    kind: str
    calls: tuple[tuple[str, dict], ...] = ()
    revision: bool = False


def service(text: str) -> str | None:
    if re.search(r"вход|авторизац|логин|login|sign.?in|\bauth\b", text):
        return "auth"
    if re.search(r"поиск|не находит|search", text):
        return "search"
    if re.search(r"загруз|upload", text):
        return "upload"
    return None


def edit_requested(text: str) -> bool:
    return bool(EDIT.search(text) and (ACTION.search(text) or EDIT_TARGET.search(text)))


def draft_payload(question: str, pending: dict | None) -> dict:
    text = question.casefold()
    _, colon, value = question.strip().partition(":")
    detail = value.strip() if colon and len(value.strip()) >= 5 else question.strip()
    priority = re.search(r"\bP[23]\b", question, re.I)
    if pending:
        payload = pending.copy()
        if priority and re.search(r"приоритет|priority", text):
            payload["priority"] = priority.group().upper()
        elif re.search(r"заголов|тем[ау]|subject", text):
            payload["subject"] = detail[:160]
        else:
            payload["description"] = detail[:4000]
        return payload
    return {
        "service_id": service(text) or "upload",
        "subject": detail[:160],
        "description": detail[:4000],
        "priority": priority.group().upper() if priority else "P3",
    }


def route(question: str, pending: dict | None) -> Intent:
    text = question.casefold()
    reference = REFERENCE.search(question)
    if reference and re.search(r"заметк|инструкц|документ|note|document", text):
        return Intent("reference", (("search_knowledge", {"query": question[:1000]}),))
    ticket = TICKET.search(question)
    if ticket:
        return Intent("ticket", (("get_ticket", {"ticket_id": ticket.group().upper()}),))
    revise = bool(pending and edit_requested(text))
    if revise or (ACTION.search(text) and PREPARE.search(text)):
        payload = draft_payload(question, pending if revise else None)
        return Intent("proposal", (("propose_ticket", payload),), revision=revise)
    if MEMORY.search(text):
        return Intent("memory")
    if re.search(r"внутренн\w* правил|internal rules", text) and not re.search(r"ссылк|link", text):
        return Intent("restricted", (("search_knowledge", {"query": question[:1000]}),))
    if UNRELEASED_DATE.search(text):
        return Intent("unknown_date")
    target = service(text)
    policy = bool(POLICY.search(text))
    account = bool(PLAN.search(text) and (
        not policy or OUR.search(text)
        or re.search(r"фактич|текущ|действующ|сейчас|проверь|actual|current|check", text)
    ))
    if not policy and CURRENT.search(text) and (target or re.search(r"статус|сервис|status", text)):
        if target is None:
            return Intent("clarify_status")
        return Intent("status", (("get_account", {}), ("get_service_status", {"service_id": target})))
    if policy:
        account = account or bool(OUR.search(text) and (
            re.search(r"\b(saml|sso)\b|загруз|upload|квот|quota", text)
        ))
        calls = (("get_account", {}),) if account else ()
        if target and re.search(r"статус|сбой|авари|инцидент|outage|status", text):
            if not account:
                calls = (("get_account", {}),)
            calls += (("get_service_status", {"service_id": target}),)
        return Intent("knowledge", (*calls, ("search_knowledge", {"query": search_query(question)})))
    if account:
        return Intent("account", (("get_account", {}),))
    return Intent("general")
