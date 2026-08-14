"""Очередь ручной проверки охраной.

Подробный UI по условию задания не проектируется. Здесь зафиксирован контракт,
который важен архитектурно:

* охрана видит ПРИЧИНУ решения человеческим языком, а не число;
* карточка не содержит эмбеддинга и не показывает базу — только текущий кадр и
  предложенного кандидата, чтобы охранник сверил глазами;
* действие охраны (`resolve`) само становится событием аудита и одновременно
  отложенной разметкой для ML (delayed label, см. docs/ml.md).
"""
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ReviewItem:
    review_id: str
    decision_id: str
    event_id: str
    gate_id: str
    frame_uri: str
    proposed_employee_id: Optional[str]
    match_score: Optional[float]
    reason_codes: List[str]
    reason_text: str
    severity: str = "normal"        # normal | alert
    created_at: float = field(default_factory=time.time)
    resolution: Optional[str] = None   # approved | rejected | escalated
    resolved_by: Optional[str] = None


class ReviewQueue:
    def __init__(self) -> None:
        self.items: Dict[str, ReviewItem] = {}

    def push(self, event: Dict[str, Any], decision, decision_id: str,
             reason_text: Dict[str, str], severity: str = "normal") -> ReviewItem:
        rid = "r-" + uuid.uuid4().hex[:8]
        item = ReviewItem(
            review_id=rid,
            decision_id=decision_id,
            event_id=event["event_id"],
            gate_id=event.get("gate_id", ""),
            frame_uri=event.get("frame_uri", ""),
            proposed_employee_id=decision.employee_id,
            match_score=decision.match_score,
            reason_codes=list(decision.reasons),
            reason_text="; ".join(reason_text.get(r, r) for r in decision.reasons
                                  if r not in ("quality_ok", "liveness_ok", "margin_ok")),
            severity=severity,
        )
        self.items[rid] = item
        return item

    def pending(self) -> List[ReviewItem]:
        return [i for i in self.items.values() if i.resolution is None]

    def resolve(self, review_id: str, resolution: str, guard_id: str) -> ReviewItem:
        """Решение охраны. В целевой системе пишется в тот же audit log и
        уезжает в обучающую выборку как delayed label."""
        item = self.items[review_id]
        item.resolution = resolution
        item.resolved_by = guard_id
        return item
