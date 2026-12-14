"""Confluence 推送使用独立的站点凭据，签名通过后只持久化页面回查通知。"""

from __future__ import annotations

import hashlib
import hmac
import json
import time

from fastapi import Depends, HTTPException, Request, Response
from jose import JWTError, jwt
from sqlalchemy.exc import SQLAlchemyError

from enterprise_kb_agent.api.server.runtime import require_index_store, settings
from enterprise_kb_agent.indexing.sync.confluence_events import (
    ConfluenceError,
    site_prefix,
    site_url,
    webhook_page_id,
)
from enterprise_kb_agent.storage.repository.sync import SyncRepository


WEBHOOK_PATH = "/api/declaration-qa/knowledge/sync/confluence"
_MAX_BODY = 1024 * 1024
# Connect 描述符中的 URL 固定为 WEBHOOK_PATH，且不带查询参数。
_CONNECT_QSH = hashlib.sha256(f"POST&{WEBHOOK_PATH}&".encode()).hexdigest()


def _valid_connect_jwt(authorization: str, client_key: str, secret: str) -> bool:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "jwt" or not token:
        return False
    try:
        claims = jwt.decode(
            token, secret, algorithms=["HS256"], issuer=client_key,
            options={"require_iss": True, "require_exp": True, "require_iat": True},
        )
    except (JWTError, ValueError, TypeError, OverflowError):
        return False
    issued, expires = claims["iat"], claims["exp"]
    now = time.time()
    return (type(issued) is int and type(expires) is int and issued <= now + 30
            and expires > max(now, issued) and claims.get("qsh") == _CONNECT_QSH)


async def _signed_notice(request: Request) -> tuple[str, str | None]:
    if not settings.confluence_webhook_enabled:
        raise HTTPException(status_code=404, detail="Confluence Webhook 未启用")
    secret = settings.confluence_webhook_secret
    client_key = settings.confluence_connect_client_key.strip()
    if not secret.strip() or (client_key and settings.confluence_edition != "cloud"):
        raise HTTPException(status_code=503, detail="Confluence Webhook 签名配置无效")
    try:
        prefix = site_prefix(site_url(settings))
    except ValueError:
        raise HTTPException(status_code=503, detail="Confluence 站点配置无效") from None
    if request.scope["query_string"]:
        raise HTTPException(status_code=400, detail="Confluence 回调地址不能带查询参数")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BODY:
            raise HTTPException(status_code=413, detail="Confluence 通知超过 1 MiB")
        body.extend(chunk)
    if client_key:
        valid = _valid_connect_jwt(request.headers.get("authorization", ""), client_key, secret)
    else:
        digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        signature = request.headers.get("x-hub-signature", "").removeprefix("sha256=")
        valid = hmac.compare_digest(signature.encode(), digest.encode())
    if not valid:
        raise HTTPException(status_code=401, detail="Confluence 通知签名无效")

    try:
        payload = json.loads(body)
        return prefix, webhook_page_id(payload, request.headers.get("x-event-key", ""))
    except (ConfluenceError, ValueError, RecursionError):
        raise HTTPException(status_code=400, detail="Confluence 通知格式或页面 ID 无效") from None


def register_confluence_routes(app):
    @app.post(WEBHOOK_PATH, status_code=202, responses={204: {"description": "忽略非页面通知"}})
    def receive_confluence(notice: tuple[str, str | None] = Depends(_signed_notice)):
        """持久化原生页面通知。Worker 将回查页面当前状态，再决定是否创建索引任务。"""
        prefix, page_id = notice
        if page_id is None:
            return Response(status_code=204)
        try:
            notice_id = SyncRepository(require_index_store().engine).notify_confluence(prefix, page_id)
        except SQLAlchemyError:
            raise HTTPException(status_code=503, detail="Confluence 通知暂时无法入库") from None
        return {"notice_id": notice_id, "page_id": page_id}
