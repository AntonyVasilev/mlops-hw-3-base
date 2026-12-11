from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

ServiceId = Literal["upload", "auth", "search"]
TicketId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,32}$")]


class ToolData(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AccountArgs(ToolData):
    pass


class SearchArgs(ToolData):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class StatusArgs(ToolData):
    service_id: ServiceId


class TicketArgs(ToolData):
    ticket_id: TicketId


class TicketRequest(StatusArgs):
    subject: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=5, max_length=4000)
    priority: Literal["P1", "P2", "P3"]


class AccountResult(ToolData):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class StatusResult(StatusArgs):
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResult(TicketRequest):
    ticket_id: TicketId
    user_id: str
    tenant_id: str
    status: str


class KnowledgeChunk(ToolData):
    document_id: str
    version: int
    chunk_id: int
    title: str
    scope: Literal["public", "tenant", "operator"] = "public"
    source_kind: str = "manual"
    text: str
    score: float
    vector_score: float
    lexical_score: float
    index_version: str


class SearchResult(ToolData):
    documents: list[KnowledgeChunk]


class ProposalResult(ToolData):
    proposal_id: str
    proposal: TicketRequest
    instruction: str


class ToolError(ToolData):
    error: str
    message: str
    http_status: int | None = None


TOOL_CONTRACTS = {
    "search_knowledge": (
        "Ищет актуальные документы, разрешённые этому пользователю.", SearchArgs, SearchResult,
    ),
    "get_account": (
        "Получает текущий тариф и сведения об организации пользователя.", AccountArgs, AccountResult,
    ),
    "get_service_status": (
        "Получает текущее состояние разрешённого сервиса.", StatusArgs, StatusResult,
    ),
    "get_ticket": (
        "Читает обращение, доступное текущему пользователю.", TicketArgs, TicketResult,
    ),
    "propose_ticket": (
        "Подготавливает проект обращения. Для создания требуется отдельное подтверждение.",
        TicketRequest, ProposalResult,
    ),
}


def _argument_schema(model: type[ToolData]) -> dict:
    schema = model.model_json_schema()
    schema.pop("title", None)
    for field in schema["properties"].values():
        field.pop("title", None)
    return schema


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": _argument_schema(arguments),
        },
    }
    for name, (description, arguments, _) in TOOL_CONTRACTS.items()
]
