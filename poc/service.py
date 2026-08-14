"""Оркестратор горячего пути: событие с камеры -> решение -> турникет -> аудит.

Это тот самый вертикальный срез, который PoC подтверждает: весь путь от кадра до
команды турникету и записи в audit log выполняется В ОДНОМ процессе на edge-узле.
Никакого обращения в центральный сервис на горячем пути нет — именно поэтому
система продолжает работать при потере сети (см. docs/architecture.md).
"""
import hashlib
import time
import uuid
from dataclasses import asdict
from typing import Any, Dict, Optional

from .audit import AuditLog, AuditRecord, IdempotencyStore
from .config import CONFIG, ServiceConfig
from .gallery import Gallery
from .policy import ALLOW, DecisionInput, decide
from .review import ReviewQueue
from .turnstile import MockTurnstile
from . import vision


class AccessService:
    def __init__(self, cfg: ServiceConfig = CONFIG, gallery: Optional[Gallery] = None):
        self.cfg = cfg
        self.gallery = gallery or Gallery(cfg.gallery_path)
        self.encoder = vision.FaceEncoder()
        self.audit = AuditLog(cfg.audit_path)
        self.idem = IdempotencyStore(cfg.idempotency_ttl_seconds)
        self.turnstile = MockTurnstile(cfg.grant_ttl_seconds, cfg.idempotency_ttl_seconds)
        self.review = ReviewQueue()

    # ------------------------------------------------------------------ #
    def verify(self, event: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # Идемпотентность на входе: повтор того же event_id возвращает прежнее
        # решение и НЕ трогает турникет второй раз.
        cached = self.idem.get(event["event_id"])
        if cached is not None:
            out = dict(cached)
            out["idempotent_replay"] = True
            return out

        meta = event.get("metadata", {}) or {}
        offline = meta.get("network") == "offline"
        cache_age = float(meta.get("cache_age_minutes", self.gallery.age_minutes()))

        # --- CV-пайплайн ---
        raw = _read_bytes(event["frame_uri"])
        frame_sha = hashlib.sha256(raw).hexdigest()[:32]
        gray = vision.load_frame(event["frame_uri"])

        det = vision.detect_face(gray)
        if det.found:
            q = vision.assess_quality(gray, det)
            live = vision.liveness_score(gray, det)
            probe = self.encoder.encode(gray, det)
            cands = self.gallery.search(probe, k=2)
            margin = Gallery.margin(cands)
        else:
            q, live, cands, margin = None, 0.0, [], 0.0

        d = decide(DecisionInput(
            face_found=det.found,
            quality=q.score if q else 0.0,
            liveness=live,
            candidates=cands,
            margin=margin,
            offline=offline,
            cache_age_minutes=cache_age,
        ), self.cfg.thresholds)

        # --- исполнение решения ---
        decision_id = "d-" + uuid.uuid4().hex[:10]
        command = "open" if d.decision == ALLOW else "hold"
        ts_res = self.turnstile.send(decision_id, command)

        requires_review = d.decision != ALLOW
        if requires_review and d.decision != "deny":
            self.review.push(event, d, decision_id, self.cfg.reason_text)
        elif d.decision == "deny":
            # deny тоже видно охране: она должна знать о попытке спуфа,
            # но турникет при этом не открывается и человека не задерживают силой
            self.review.push(event, d, decision_id, self.cfg.reason_text, severity="alert")

        latency_ms = int((time.perf_counter() - t0) * 1000)

        rec = self.audit.append(AuditRecord(
            audit_id="a-" + uuid.uuid4().hex[:10],
            decision_id=decision_id,
            event_id=event["event_id"],
            gate_id=event.get("gate_id", ""),
            camera_id=event.get("camera_id", ""),
            captured_at=event.get("captured_at", ""),
            decided_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            decision=d.decision,
            employee_id=d.employee_id,
            match_score=_r(d.match_score),
            margin_to_second_best=_r(d.margin_to_second_best),
            quality={
                "face_detected": det.found,
                "quality_score": q.score if q else 0.0,
                "liveness_score": round(live, 4),
                "sharpness": q.sharpness if q else None,
                "exposure": q.exposure if q else None,
                "occlusion": q.occlusion if q else None,
            },
            reasons=d.reasons,
            turnstile_command=ts_res.status,
            requires_human_review=requires_review,
            degraded_mode=d.degraded_mode,
            latency_ms=latency_ms,
            gallery_version=self.gallery.meta.version,
            model_versions={"encoder": self.encoder.name, "policy": "rules-v1"},
            frame_sha256=frame_sha,
        ))

        resp = {
            "event_id": event["event_id"],
            "decision_id": decision_id,
            "decision": d.decision,
            "employee_id": d.employee_id,
            "match_score": _r(d.match_score),
            "margin_to_second_best": _r(d.margin_to_second_best),
            "quality": {
                "face_detected": det.found,
                "quality_score": q.score if q else 0.0,
                "liveness_score": round(live, 4),
            },
            "reasons": d.reasons,
            "turnstile_command": "open" if ts_res.applied else "hold",
            "requires_human_review": requires_review,
            "degraded_mode": d.degraded_mode,
            "audit_id": rec.audit_id,
            "latency_ms": latency_ms,
        }
        self.idem.put(event["event_id"], decision_id, resp)
        return resp


def _r(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(float(v), 4)


def _read_bytes(frame_uri: str) -> bytes:
    path = frame_uri[len("file://"):] if frame_uri.startswith("file://") else frame_uri
    with open(path, "rb") as f:
        return f.read()
