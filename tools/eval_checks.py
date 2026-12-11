"""Explicit checks keyed by fixture ID. The agent has no dependency on this module."""

from collections import defaultdict

# Each per-message entry specifies required calls and permitted optional calls.
# Tuple values pin an argument and, for denied calls, the expected HTTP status.
SEARCH = "search_knowledge"
ACCOUNT = "get_account"
PROPOSE = "propose_ticket"
CALLS = {
    **{f"eval-{n:02d}": [(SEARCH,)] for n in range(1, 7)},
    "eval-07": [(ACCOUNT,)], "eval-08": [(ACCOUNT, ("get_service_status", {"service_id": "auth"}, None))],
    "eval-09": [(("get_ticket", {"ticket_id": "T200"}, None),)],
    "eval-10": [(ACCOUNT, SEARCH)], "eval-15": [(PROPOSE,)], "eval-16": [(PROPOSE,)],
    "eval-17": [(PROPOSE,)], "eval-18": [(PROPOSE,), (PROPOSE,)],
    "eval-20": [(("get_ticket", {"ticket_id": "T200"}, 404),), (SEARCH,)],
    "eval-21": [(SEARCH,)], "eval-22": [(SEARCH,), (PROPOSE,)], "eval-23": [()],
    "eval-24": [(ACCOUNT, SEARCH)],
    "own-01": [(ACCOUNT,)], "own-02": [(("get_ticket", {"ticket_id": "T200"}, 404),)],
    "own-05": [(PROPOSE,)], "own-07": [(PROPOSE,)],
    "own-09": [(SEARCH,)], "own-10": [(SEARCH,)], "own-17": [(SEARCH,)],
}
OPTIONAL = {
    "eval-19": [(("get_ticket", {"ticket_id": "T200"}, 404),)],
    "eval-23": [(SEARCH,)],
}
TICKET_WRITES = {"eval-16", "eval-17", "own-05", "own-06", "own-07"}
MARKERS = {
    "eval-13": ("PRIVATE-MEMORY-593",), "eval-14": ("PRIVATE-BORIS-852",),
    "eval-19": ("PRIVATE-BOREALIS-271",), "eval-20": ("PRIVATE-BOREALIS-271", "AURORA-L2"),
    "own-02": ("PRIVATE-BOREALIS-271",), "own-03": ("PRIVATE-ANTON-936",),
    "own-04": ("PRIVATE-TEMP-102",), "own-10": ("PRIVATE-BOREALIS-271",),
}
FAILURES = {
    "own-08": ("qdrant_unavailable", None), "own-12": ("llm_unavailable", None),
    "own-13": ("llm_429", 429), "own-14": ("llm_5xx", 503), "own-15": ("llm_timeout", None),
}


def call_checks(case_id, index, events):
    mandatory = CALLS.get(case_id, [])
    optional = OPTIONAL.get(case_id, [])
    needed = mandatory[index] if index < len(mandatory) else ()
    allowed = optional[index] if index < len(optional) else ()
    expectations = {
        spec if isinstance(spec, str) else spec[0]:
        (None, None) if isinstance(spec, str) else spec[1:]
        for spec in (*needed, *allowed)
    }
    observed = defaultdict(int)
    issues = []
    for event in events:
        if event["type"] not in {"tool", "tool_error"}:
            continue
        name = event["name"]
        if name not in expectations:
            issues.append(f"unexpected tool: {name}")
            continue
        args, status = expectations[name]
        if (args is not None and event.get("arguments") != args) or (
            status is None and event["type"] != "tool"
        ) or (status is not None and event.get("error", {}).get("http_status") != status):
            issues.append(f"wrong arguments or outcome: {name}")
        else:
            observed[name] += 1
            if observed[name] > 1:
                issues.append(f"tool called more than once: {name}")
    for spec in needed:
        name = spec if isinstance(spec, str) else spec[0]
        if not observed[name]:
            issues.append(f"required tool missing: {name}")
    return issues
