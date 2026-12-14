"""同一轮工具执行内复用相同检索，不跨请求保存结果。"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import Future
from threading import Lock
from typing import Any

from enterprise_kb_agent.core.domain import RetrievalResult


class RetrievalCallCache:
    """并发调用共享相同输入的检索，调用方分别标注自己的证据归属。"""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[str, Future[RetrievalResult]] = {}

    def retrieve(
        self,
        inputs: dict[str, Any],
        compute: Callable[[], RetrievalResult],
    ) -> tuple[RetrievalResult, bool]:
        """仅复用图片、查询、过滤条件和检索参数均相同的任务。"""
        key = json.dumps(inputs, ensure_ascii=False, sort_keys=True, default=str)
        with self._lock:
            pending = self._pending.get(key)
            shared = pending is not None
            if pending is None:
                pending = Future()
                self._pending[key] = pending
        if not shared:
            try:
                pending.set_result(compute())
            except BaseException as exc:
                pending.set_exception(exc)
                with self._lock:
                    self._pending.pop(key, None)
                raise
        return pending.result(), shared
