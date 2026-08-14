"""Мок контроллера турникета.

Реальная интеграция не делается по условию задания. Здесь важен только контракт,
который защищает от двойного открытия:

* команда `open_once` несёт `decision_id` как ключ идемпотентности;
* контроллер помнит выданные decision_id в течение TTL и повторную команду
  с тем же ключом игнорирует (возвращает already_applied);
* разрешение живёт `grant_ttl_seconds`; если человек не прошёл — оно сгорает,
  турникет закрывается сам. «Открыто до прохода» — недопустимое состояние:
  так проходит второй человек следом (tailgating).
"""
import threading
import time
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class TurnstileResult:
    applied: bool
    status: str          # opened | already_applied | denied_noop
    decision_id: str


class MockTurnstile:
    def __init__(self, grant_ttl_seconds: int = 8, idempotency_ttl_seconds: int = 30):
        self.grant_ttl = grant_ttl_seconds
        self.idem_ttl = idempotency_ttl_seconds
        self._seen: Dict[str, float] = {}
        self._lock = threading.Lock()
        self.commands: List[dict] = []      # журнал для demo/тестов

    def send(self, decision_id: str, command: str) -> TurnstileResult:
        with self._lock:
            now = time.time()
            for k in [k for k, ts in self._seen.items() if now - ts > self.idem_ttl]:
                del self._seen[k]

            if command != "open":
                self.commands.append({"decision_id": decision_id, "command": "noop", "ts": now})
                return TurnstileResult(False, "denied_noop", decision_id)

            if decision_id in self._seen:
                # ретрай той же команды — турникет НЕ открывается повторно
                return TurnstileResult(False, "already_applied", decision_id)

            self._seen[decision_id] = now
            self.commands.append({"decision_id": decision_id, "command": "open_once",
                                  "grant_ttl_s": self.grant_ttl, "ts": now})
            return TurnstileResult(True, "opened", decision_id)

    @property
    def open_count(self) -> int:
        return sum(1 for c in self.commands if c["command"] == "open_once")
