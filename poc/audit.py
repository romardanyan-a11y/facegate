"""Audit log решений о доступе + идемпотентность.

Что пишем: ТОЛЬКО метаданные решения. Ни кадра, ни эмбеддинга в аудите нет —
иначе audit log сам становится биометрической базой с другим (более слабым)
контуром доступа. Для связи с кадром пишем его хеш: расследовать инцидент можно,
восстановить лицо из лога — нельзя.

В целевой системе это append-only хранилище с WORM-семантикой и подписью
цепочки (prev_hash), чтобы запись нельзя было задним числом отредактировать.
Здесь цепочка хешей реализована, WORM — нет (обычный файл).
"""
import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


@dataclass
class AuditRecord:
    audit_id: str
    decision_id: str
    event_id: str
    gate_id: str
    camera_id: str
    captured_at: str
    decided_at: str
    decision: str
    employee_id: Optional[str]
    match_score: Optional[float]
    margin_to_second_best: Optional[float]
    quality: Dict[str, Any]
    reasons: list
    turnstile_command: str
    requires_human_review: bool
    degraded_mode: bool
    latency_ms: int
    gallery_version: str
    model_versions: Dict[str, str]
    frame_sha256: str
    prev_hash: str = ""
    record_hash: str = ""


class AuditLog:
    """Потокобезопасная запись + хеш-цепочка."""

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._prev = self._tail_hash()

    def _tail_hash(self) -> str:
        if not os.path.exists(self.path):
            return "genesis"
        last = ""
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if not last:
            return "genesis"
        try:
            return json.loads(last).get("record_hash", "genesis")
        except json.JSONDecodeError:
            return "genesis"

    def append(self, rec: AuditRecord) -> AuditRecord:
        with self._lock:
            rec.prev_hash = self._prev
            body = json.dumps(asdict(rec), sort_keys=True, ensure_ascii=False)
            rec.record_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            self._prev = rec.record_hash
        return rec

    def read_all(self) -> list:
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def verify_chain(self) -> bool:
        """Проверка целостности: удаление или правка записи рвёт цепочку."""
        prev = "genesis"
        for row in self.read_all():
            if row.get("prev_hash") != prev:
                return False
            stored = row.pop("record_hash")
            row["record_hash"] = ""
            body = json.dumps(row, sort_keys=True, ensure_ascii=False)
            if hashlib.sha256(body.encode("utf-8")).hexdigest()[:32] != stored:
                return False
            prev = stored
        return True


@dataclass
class _Entry:
    decision_id: str
    payload: dict
    ts: float = field(default_factory=time.time)


class IdempotencyStore:
    """Гарантия «одно событие — одно решение — одно открытие турникета».

    Ключ — event_id с камеры. Повторная доставка того же события (ретрай сети,
    дубль от edge-агента) возвращает ТО ЖЕ решение и НЕ шлёт вторую команду
    турникету. Это и есть защита от двойного открытия на уровне контракта.
    """

    def __init__(self, ttl_seconds: int = 30):
        self.ttl = ttl_seconds
        self._d: Dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def get(self, event_id: str) -> Optional[dict]:
        with self._lock:
            self._gc()
            e = self._d.get(event_id)
            return e.payload if e else None

    def put(self, event_id: str, decision_id: str, payload: dict) -> None:
        with self._lock:
            self._d[event_id] = _Entry(decision_id, payload)

    def _gc(self) -> None:
        now = time.time()
        for k in [k for k, v in self._d.items() if now - v.ts > self.ttl]:
            del self._d[k]
