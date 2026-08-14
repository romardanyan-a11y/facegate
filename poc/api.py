"""HTTP-контракт горячего пути.

В целевой архитектуре этот сервис живёт НА edge-узле проходной, а не в центре:
камера-агент шлёт событие на localhost, ответ уходит контроллеру турникета.
Центральный сервис получает только асинхронную копию решения для аудита.
Именно поэтому эндпоинт не требует сети наружу.
"""
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import AccessService

app = FastAPI(title="FaceGate edge access service", version="0.1.0")
_svc: Optional[AccessService] = None


def service() -> AccessService:
    global _svc
    if _svc is None:
        _svc = AccessService()
    return _svc


class VerifyRequest(BaseModel):
    event_id: str
    gate_id: str
    camera_id: str
    captured_at: str
    frame_uri: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


@app.post("/v1/access/verify")
def verify(req: VerifyRequest) -> Dict[str, Any]:
    try:
        return service().verify(req.model_dump())
    except FileNotFoundError:
        # Кадр недоступен — это отказ инфраструктуры, а не решение о доступе.
        # Турникет не открывается, событие уходит охране.
        raise HTTPException(status_code=422, detail="frame_unavailable")


@app.get("/v1/review/pending")
def pending() -> Dict[str, Any]:
    """Очередь охраны. UI по условию задания не проектируется."""
    return {"items": [
        {"review_id": i.review_id, "event_id": i.event_id, "gate_id": i.gate_id,
         "severity": i.severity, "proposed_employee_id": i.proposed_employee_id,
         "reason": i.reason_text, "frame_uri": i.frame_uri}
        for i in service().review.pending()]}


class ResolveRequest(BaseModel):
    resolution: str      # approved | rejected | escalated
    guard_id: str


@app.post("/v1/review/{review_id}/resolve")
def resolve(review_id: str, req: ResolveRequest) -> Dict[str, Any]:
    """Решение охраны. Оно НЕ открывает турникет из этого эндпоинта: открытие —
    отдельная явная команда оператора на пульте. Здесь фиксируется вердикт,
    который идёт в аудит и в обучающую выборку как delayed label."""
    if req.resolution not in ("approved", "rejected", "escalated"):
        raise HTTPException(400, "bad resolution")
    try:
        item = service().review.resolve(review_id, req.resolution, req.guard_id)
    except KeyError:
        raise HTTPException(404, "review not found")
    return {"review_id": item.review_id, "resolution": item.resolution,
            "resolved_by": item.resolved_by}


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    s = service()
    age = s.gallery.age_minutes()
    stale = age > s.cfg.thresholds.cache_max_age_minutes
    return {"status": "degraded" if stale else "ok",
            "gallery_version": s.gallery.meta.version,
            "gallery_size": len(s.gallery),
            "gallery_age_minutes": round(age, 1),
            "stale_cache": stale}
