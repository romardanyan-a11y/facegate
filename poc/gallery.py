"""Галерея сотрудников на edge-узле: эмбеддинги + access policy + поиск 1:N.

В PoC поиск — полный перебор по numpy. Это ОСОЗНАННОЕ упрощение: на 20 демо-лицах
ANN-индекс бессмыслен. В целевой системе здесь HNSW (hnswlib/FAISS) с теми же
границами интерфейса — `search()` возвращает top-k, всё остальное не меняется.
Оценка: HNSW на 200k векторов x 512d, M=32, efSearch=64 — ~5-10 мс на CPU edge-узла
и ~700 МБ RAM, что укладывается в бюджет (см. docs/architecture.md).

Важно: на edge лежит НЕ вся база, а срез «сотрудники с правом прохода на эту
площадку + активные за последние 90 дней». Это и бюджет памяти, и минимизация
данных: на проходной физически нет шаблонов тех, кто через неё не ходит.
"""
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Candidate:
    employee_id: str
    score: float
    revoked: bool


@dataclass
class GalleryMeta:
    version: str
    built_at: str
    site_id: str


class Gallery:
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        self.meta = GalleryMeta(blob["version"], blob["built_at"], blob["site_id"])
        self.employee_ids: List[str] = [e["employee_id"] for e in blob["employees"]]
        self.revoked = {e["employee_id"]: bool(e.get("revoked", False)) for e in blob["employees"]}
        self.names = {e["employee_id"]: e.get("display_name", "") for e in blob["employees"]}
        mat = np.asarray([e["embedding"] for e in blob["employees"]], dtype=np.float32)
        # эмбеддинги хранятся L2-нормированными -> косинус = скалярное произведение
        self.matrix = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)

    def __len__(self) -> int:
        return len(self.employee_ids)

    def age_minutes(self, now: Optional[datetime] = None) -> float:
        now = now or datetime.now(timezone.utc)
        built = datetime.fromisoformat(self.meta.built_at.replace("Z", "+00:00"))
        return max(0.0, (now - built).total_seconds() / 60.0)

    def search(self, probe: np.ndarray, k: int = 2) -> List[Candidate]:
        """top-k по косинусной близости. Заменяется на HNSW без смены контракта."""
        scores = self.matrix @ probe
        k = min(k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [Candidate(self.employee_ids[i], float(scores[i]), self.revoked[self.employee_ids[i]])
                for i in idx]

    @staticmethod
    def margin(cands: List[Candidate]) -> float:
        """Отрыв первого кандидата от второго. Ключевая величина: высокий score
        сам по себе ничего не значит, если рядом стоит второй такой же."""
        if len(cands) < 2:
            return 1.0
        return float(cands[0].score - cands[1].score)
