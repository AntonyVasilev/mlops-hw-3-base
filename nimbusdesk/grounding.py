"""Select relevant evidence and derive simple comparisons from current policy text."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    name: str
    question: re.Pattern
    document: re.Pattern
    terms: str


TOPICS = tuple(Topic(name, re.compile(question, re.I), re.compile(document, re.I), terms)
               for name, question, document, terms in (
    ("rate", r"retry-after|\b429\b|запрос.*минут|rate limit", r"ограничения API|rate limit",
     "ограничения API частота запросов Retry-After"),
    ("sharing", r"(публичн\w*|public)\s+(ссылк|link)", r"публичн\w* ссылк|public link",
     "публичные ссылки ограничение организации пароль"),
    ("retention", r"корзин|удал[её]н|retention|trash", r"удал[её]нных файлов|trash|retention",
     "корзина срок восстановления удалённых файлов"),
    ("versions", r"верси|истори[ияю] файл|version history", r"версии файлов|version history",
     "количество последних версий одного файла"),
    ("sso", r"\bsaml\b|\bsso\b", r"единый вход|\bsaml\b|\bsso\b",
     "доступность SAML SSO единый вход"),
    ("linux", r"linux|\broot\b|\btls\b", r"работа в Linux|linux client",
     "официальный настольный клиент Linux веб-интерфейс TLS"),
    ("size", r"(размер|лимит|size).*(файл|загруз|file)|\d+\s*(миб|гиб|mib|gib)\b",
     r"размер загружаемого файла|upload size", "максимальный размер одного загружаемого файла"),
    ("escalation", r"эскалац|escalation", r"очередь эскалации|escalation queue",
     "внутренняя очередь эскалации памятка оператора"),
))

SIZE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(МиБ|ГиБ|MiB|GiB)\b", re.I)
DAYS = re.compile(r"\b(\d+)\s*(?:дней|дня|день|days?)\b", re.I)
LIMIT = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]+)\s*(?:[—–:-]|составляет)\s*(\d+)", re.I)
RETRY = re.compile(r"retry-after\s*[:=]?\s*(\d+)", re.I)


def topic_for(question: str) -> Topic | None:
    return next((topic for topic in TOPICS if topic.question.search(question)), None)


def search_query(question: str) -> str:
    topic = topic_for(question)
    if not topic:
        return question[:1000]
    return f"{question[:920]} {topic.terms}"


def applicable_documents(question: str, documents: list[dict]) -> list[dict]:
    manuals = [doc for doc in documents if doc["source_kind"] == "manual"]
    topic = topic_for(question)
    if not topic:
        return manuals[:2]
    matches = [
        doc for doc in manuals
        if topic.document.search(doc["title"] if topic.name != "escalation" else doc["text"])
        or (topic.name == "sharing" and doc.get("scope") == "tenant"
            and topic.document.search(doc["text"]))
    ]
    return matches[:3]


def _quantity(match) -> float:
    units = match[2].casefold()
    value = float(match[1].replace(",", "."))
    return value * (1024 if units in {"гиб", "gib"} else 1)


def policy_comparison(question: str, documents: list[dict], account: dict) -> str | None:
    topic = topic_for(question)
    if not topic or not documents:
        return None
    text = documents[0]["text"]
    amounts = LIMIT.findall(text)
    limits = {plan.casefold(): amount for plan, amount in amounts}
    plan = account.get("plan") or next(
        (name for name, _ in amounts if re.search(rf"\b{re.escape(name)}\b", question, re.I)), None,
    )
    limit = limits.get(plan.casefold()) if plan else None
    if topic.name == "size" and limit:
        size = SIZE.search(question)
        if size:
            comparison = "укладывается в лимит" if _quantity(size) <= int(limit) else "превышает лимит"
            return f"Лимит {plan} — {limit} МиБ. Размер {size.group(0)} {comparison}."
    if topic.name == "retention" and limit:
        age = DAYS.search(question)
        if age:
            comparison = "срок ещё не истёк" if int(age[1]) <= int(limit) else "срок истёк"
            caveat = next((sentence.strip() for sentence in text.split(".")
                           if re.search(r"ручн\w*.*очист", sentence, re.I)), "")
            return (
                f"Срок хранения на {plan} — {limit} дней. Для {age.group(0)} {comparison}."
                + (f" {caveat}." if caveat else "")
            )
    if topic.name == "rate" and limit:
        delay = RETRY.search(question)
        if delay:
            return (
                f"На {plan} действует лимит {limit} запросов в минуту. "
                f"Повторите запрос не раньше чем через {delay[1]} секунд."
            )
    if topic.name == "sso" and account.get("plan"):
        exclusive = re.search(r"только на ([A-Za-z][\w-]+)", text)
        if exclusive:
            return (
                f"Текущий тариф вашей организации — {plan}. "
                + ("SAML SSO доступен." if plan.casefold() == exclusive[1].casefold()
                   else f"SAML SSO доступен только на {exclusive[1]}.")
            )
    return None
