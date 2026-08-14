"""Пороги и параметры политики доступа.

Все значения вынесены в один модуль намеренно: в целевой архитектуре это
подписанный policy-манифест, который центральный сервис раскатывает на edge-узлы
(см. docs/architecture.md, раздел "Синхронизация политики"). Менять пороги
редеплоем кода нельзя — это операционное действие службы безопасности.
"""
from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class Thresholds:
    # --- матчинг ---
    # T_allow выбран по операционной точке FAR (impostor) = 1e-6 на валидации;
    # см. docs/ml.md, раздел "Выбор порогов". Для PoC это синтетическая калибровка.
    match_allow: float = 0.72
    # ниже match_review матч считается несостоявшимся -> deny (никого не нашли)
    match_review: float = 0.55
    # отрыв от второго кандидата: защита от identity swap на близких лицах
    # (близнецы, родственники, просто близкие эмбеддинги в базе на 200k+)
    min_margin: float = 0.08

    # --- качество кадра ---
    quality_min: float = 0.55          # ниже -> кадр не пригоден, повтор/manual
    # --- liveness ---
    liveness_min: float = 0.60         # ниже -> deny (явный спуф) или manual
    liveness_hard_deny: float = 0.35   # ниже -> deny без вариантов

    # --- деградация ---
    # Максимальный возраст edge-кеша, при котором ещё можно открывать турникет
    # автоматически. Это ограничение задаёт SLA на отзыв доступа: уволенный
    # сотрудник не должен пройти позже, чем через cache_max_age_minutes.
    cache_max_age_minutes: int = 60
    # В offline-режиме порог поднимается: цена ошибки выше, проверить нечем.
    offline_match_allow: float = 0.80


@dataclass(frozen=True)
class ServiceConfig:
    thresholds: Thresholds = field(default_factory=Thresholds)
    # окно идемпотентности для команды турникету
    idempotency_ttl_seconds: int = 30
    # сколько живёт разрешение на проход, если человек не прошёл
    grant_ttl_seconds: int = 8
    audit_path: str = "demo/audit_log.jsonl"
    gallery_path: str = "demo/employees.json"
    # Причины решения -> человекочитаемый текст для консоли охраны.
    # Сотруднику показывается ТОЛЬКО нейтральное сообщение (см. risks-and-ops.md).
    reason_text: Dict[str, str] = field(default_factory=lambda: {
        "no_face": "лицо не обнаружено в кадре",
        "quality_low": "низкое качество кадра (свет/резкость/перекрытие)",
        "liveness_low": "не подтверждена живость: возможен спуф",
        "liveness_hard_fail": "явные признаки предъявления фото или экрана",
        "no_match": "совпадений в базе не найдено",
        "low_margin": "два близких кандидата, идентификация неоднозначна",
        "below_allow": "совпадение ниже порога автопропуска",
        "stale_cache": "устаревший кеш базы на проходной, отзыв доступа мог не доехать",
        "revoked": "доступ отозван",
        "quality_ok": "качество кадра достаточное",
        "liveness_ok": "живость подтверждена",
        "match_above_allow_threshold": "совпадение выше порога автопропуска",
        "margin_ok": "отрыв от второго кандидата достаточен",
    })


CONFIG = ServiceConfig()
