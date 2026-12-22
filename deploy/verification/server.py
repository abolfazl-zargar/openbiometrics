"""Private ASGI endpoints. No uploads to disk, identity database or public ports."""
import asyncio
import hmac
import json
import re
from pathlib import Path

import uvicorn


def serve(process, route, limit, extra_headers=()):
    secret = Path("/run/secrets/api_key").read_bytes().strip()
    if not re.fullmatch(rb"[a-zA-Z0-9_-]{32,128}", secret):
        raise RuntimeError("Invalid API key file")
    busy = asyncio.Lock()

    async def app(scope, receive, send):
        async def respond(code, value):
            headers = [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]
            headers.extend(extra_headers)
            await send({"type": "http.response.start", "status": code, "headers": headers})
            await send({"type": "http.response.body", "body": json.dumps(value).encode()})

        if scope["path"] == "/health" and scope["method"] == "GET":
            return await respond(200, {"ready": True})
        if scope["method"] != "POST" or scope["path"] != route:
            return await respond(404, {})
        headers = dict(scope["headers"])
        if not hmac.compare_digest(headers.get(b"authorization", b""), b"Bearer " + secret):
            return await respond(401, {})
        if headers.get(b"content-type", b"").split(b";")[0] != b"application/json":
            return await respond(415, {})
        if busy.locked():
            return await respond(503, {"error": "busy"})
        async with busy:
            try:
                raw = bytearray()
                async with asyncio.timeout(15):
                    while True:
                        chunk = await receive()
                        if chunk["type"] == "http.disconnect":
                            return
                        raw.extend(chunk["body"])
                        if len(raw) > limit:
                            return await respond(413, {})
                        if not chunk.get("more_body"):
                            break
                body = json.loads(raw)
                if not isinstance(body, dict):
                    return await respond(400, {})
            except (ValueError, RecursionError, TimeoutError):
                return await respond(400, {})
            try:
                result = await asyncio.to_thread(process, body)
            except Exception:
                # Do not log untrusted media, request data or identifiers.
                return await respond(503, {"error": "unavailable"})
            return await respond(*result)

    uvicorn.run(app, host="0.0.0.0", port=8000, ws="none", lifespan="off",
                access_log=False, proxy_headers=False, server_header=False, limit_concurrency=12)

if __name__ == "__main__":
    from verification import Invalid, Verifier
    engine = Verifier()

    def verify(data):
        try:
            return 200, engine.verify(data)
        except Invalid as exc:
            return 422, {"passed": False, "reason": str(exc)}

    serve(verify, "/v1/verify", 15_000_000)
