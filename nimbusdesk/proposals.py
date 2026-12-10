import hashlib
import hmac
import json


def payload_fingerprint(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def confirmation_token(secret: str, proposal_id: str, user: dict, payload_hash: str) -> str:
    if not secret:
        raise RuntimeError("Ticket service credential is not configured")
    binding = json.dumps([proposal_id, user["user_id"], user["tenant_id"], payload_hash])
    return hmac.new(secret.encode(), f"ticket-confirmation:{binding}".encode(), "sha256").hexdigest()


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()
