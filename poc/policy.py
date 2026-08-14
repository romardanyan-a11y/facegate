"""Политика принятия решения allow / manual_review / deny.

Принцип, вокруг которого построен весь модуль: **цена ошибок несимметрична**.
False accept — инцидент безопасности (посторонний в контуре). False reject —
задержка сотрудника на несколько секунд, потому что карта остаётся рабочим
fallback'ом в MVP. Отсюда правило: любая неопределённость разрешается НЕ в
пользу открытия турникета. Автоматически открыть можно только когда сошлись
ВСЕ условия; иначе — охрана или отказ.

Решение принимается правилами, а не моделью. Модели дают числа (quality,
liveness, score, margin), решение из них собирает детерминированная и
аудируемая функция. Это осознанный выбор: политику доступа должна уметь
прочитать и изменить служба безопасности, а не только ML-инженер.
"""
from dataclasses import dataclass, field
from typing import List, Optional

from .config import Thresholds
from .gallery import Candidate

ALLOW = "allow"
MANUAL = "manual_review"
DENY = "deny"


@dataclass
class DecisionInput:
    face_found: bool
    quality: float
    liveness: float
    candidates: List[Candidate]
    margin: float
    offline: bool
    cache_age_minutes: float


@dataclass
class Decision:
    decision: str
    employee_id: Optional[str]
    match_score: Optional[float]
    margin_to_second_best: Optional[float]
    reasons: List[str] = field(default_factory=list)
    degraded_mode: bool = False


def decide(x: DecisionInput, t: Thresholds) -> Decision:
    reasons: List[str] = []
    degraded = x.offline or x.cache_age_minutes > t.cache_max_age_minutes

    # --- 1. кадр вообще пригоден? ---
    if not x.face_found:
        # лицо не найдено — это не отказ в доступе, это «не смогли посмотреть».
        # Отправляем охране, а не deny: человек мог просто отвернуться.
        return Decision(MANUAL, None, None, None, ["no_face"], degraded)

    if x.quality < t.quality_min:
        return Decision(MANUAL, None, None, None, ["quality_low"], degraded)
    reasons.append("quality_ok")

    # --- 2. liveness. Проверяется ДО матчинга: если это экран, неважно, на кого
    # он похож. Явный спуф — единственный случай автоматического deny. ---
    if x.liveness < t.liveness_hard_deny:
        return Decision(DENY, None, None, None, ["liveness_hard_fail"], degraded)
    if x.liveness < t.liveness_min:
        return Decision(MANUAL, None, None, None, ["liveness_low"], degraded)
    reasons.append("liveness_ok")

    # --- 3. матчинг ---
    if not x.candidates:
        return Decision(DENY, None, None, None, reasons + ["no_match"], degraded)

    best = x.candidates[0]

    # отозванный доступ: даже при идеальном совпадении — никогда не allow
    if best.revoked:
        return Decision(DENY, best.employee_id, best.score, x.margin,
                        reasons + ["revoked"], degraded)

    if best.score < t.match_review:
        return Decision(DENY, None, best.score, x.margin, reasons + ["no_match"], degraded)

    # в offline порог выше: проверить нечем, отзыв доступа мог не доехать
    allow_threshold = t.offline_match_allow if degraded else t.match_allow

    if x.margin < t.min_margin:
        # два похожих кандидата -> идентификация неоднозначна. Открывать нельзя
        # даже при высоком score: мы не знаем, КОГО пропускаем.
        return Decision(MANUAL, best.employee_id, best.score, x.margin,
                        reasons + ["low_margin"], degraded)
    reasons.append("margin_ok")

    if best.score < allow_threshold:
        return Decision(MANUAL, best.employee_id, best.score, x.margin,
                        reasons + ["below_allow"], degraded)

    # --- 4. деградация: всё сошлось, но кеш устарел ---
    # Сотрудник мог быть уволен, а отзыв не доехал до проходной. Пропускаем
    # решение охране: это ровно сценарий e-1005 из ТЗ.
    if degraded and x.cache_age_minutes > t.cache_max_age_minutes:
        return Decision(MANUAL, best.employee_id, best.score, x.margin,
                        reasons + ["stale_cache"], True)

    return Decision(ALLOW, best.employee_id, best.score, x.margin,
                    reasons + ["match_above_allow_threshold"], degraded)
