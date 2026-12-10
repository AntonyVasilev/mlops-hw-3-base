import httpx

from nimbusdesk.settings import DOMAIN_API_TOKEN, DOMAIN_API_URL


class DomainAPI:
    def __init__(self):
        self.client = httpx.AsyncClient(
            base_url=DOMAIN_API_URL,
            timeout=httpx.Timeout(5.0, connect=2.0),
            headers={"X-Service-Token": DOMAIN_API_TOKEN},
        )

    async def request(self, method: str, path: str, user: dict, **kwargs):
        headers = {**kwargs.pop("headers", {}), "X-User-Id": user["user_id"]}
        response = await self.client.request(method, path, headers=headers, **kwargs)
        response.raise_for_status()
        return response.json()

    async def account(self, user: dict) -> dict:
        return await self.request("GET", "/account", user)

    async def service_status(self, service_id: str, user: dict) -> dict:
        return await self.request("GET", f"/service-status/{service_id}", user)

    async def ticket(self, ticket_id: str, user: dict) -> dict:
        return await self.request("GET", f"/tickets/{ticket_id}", user)

    async def create_ticket(self, proposal: dict, user: dict, idempotency_key: str) -> dict:
        last_error = None
        for attempt in range(2):
            try:
                return await self.request(
                    "POST",
                    "/tickets",
                    user,
                    json=proposal,
                    headers={"Idempotency-Key": idempotency_key},
                )
            except httpx.HTTPStatusError as exc:
                last_error = exc
                if exc.response.status_code not in {429, 500, 502, 503, 504} or attempt == 1:
                    raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt == 1:
                    raise
        raise RuntimeError("Ticket API retries exhausted") from last_error

    async def close(self):
        await self.client.aclose()

