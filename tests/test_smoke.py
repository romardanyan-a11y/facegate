"""Smoke-тесты: проверяют не «код запускается», а инварианты безопасности.

Главный инвариант: НИ ОДИН рискованный сценарий не открывает турникет.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from poc.config import CONFIG, ServiceConfig, Thresholds  # noqa: E402
from poc.service import AccessService  # noqa: E402


def load(event_id):
    with open("demo/events/%s.json" % event_id, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture()
def svc(tmp_path):
    cfg = ServiceConfig(thresholds=Thresholds(),
                        audit_path=str(tmp_path / "audit.jsonl"),
                        gallery_path="demo/employees.json")
    return AccessService(cfg)


# --------------------------------------------------------------- happy path
def test_happy_path_opens_turnstile_once(svc):
    r = svc.verify(load("e-1001"))
    assert r["decision"] == "allow"
    assert r["employee_id"] == "emp-4821"
    assert r["turnstile_command"] == "open"
    assert r["requires_human_review"] is False
    assert svc.turnstile.open_count == 1


def test_latency_budget(svc):
    r = svc.verify(load("e-1001"))
    # PoC на порядок быстрее бюджета; проверка сторожит регрессию пайплайна
    assert r["latency_ms"] < 1000


# ------------------------------------------------------------- risky paths
@pytest.mark.parametrize("event_id,expected,reason", [
    ("e-1002", "manual_review", "quality_low"),
    ("e-1003", "deny", "liveness_hard_fail"),
    ("e-1004", "manual_review", "low_margin"),
    ("e-1005", "manual_review", "stale_cache"),
])
def test_risky_paths_never_open(svc, event_id, expected, reason):
    r = svc.verify(load(event_id))
    assert r["decision"] == expected
    assert reason in r["reasons"]
    assert r["turnstile_command"] != "open"
    assert svc.turnstile.open_count == 0


def test_spoof_raises_alert_to_guard(svc):
    svc.verify(load("e-1003"))
    alerts = [i for i in svc.review.pending() if i.severity == "alert"]
    assert len(alerts) == 1


def test_revoked_employee_never_allowed(svc):
    """Отозванный доступ не открывает турникет даже при идеальном совпадении."""
    svc.gallery.revoked["emp-4821"] = True
    r = svc.verify(load("e-1001"))
    assert r["decision"] == "deny"
    assert "revoked" in r["reasons"]
    assert svc.turnstile.open_count == 0


# ---------------------------------------------------------- идемпотентность
def test_replay_does_not_open_twice(svc):
    a = svc.verify(load("e-1001"))
    b = svc.verify(load("e-1001"))
    assert b["idempotent_replay"] is True
    assert a["decision_id"] == b["decision_id"]
    assert svc.turnstile.open_count == 1


def test_turnstile_ignores_duplicate_command(svc):
    svc.turnstile.send("d-test", "open")
    res = svc.turnstile.send("d-test", "open")
    assert res.applied is False
    assert res.status == "already_applied"
    assert svc.turnstile.open_count == 1


# ------------------------------------------------------------------- аудит
def test_audit_has_reason_and_chain(svc):
    for e in ("e-1001", "e-1003", "e-1005"):
        svc.verify(load(e))
    rows = svc.audit.read_all()
    assert len(rows) == 3
    assert all(r["reasons"] for r in rows)
    assert all(r["gallery_version"] for r in rows)
    assert svc.audit.verify_chain() is True


def test_audit_stores_no_biometrics(svc):
    """В аудите не должно быть ни кадра, ни эмбеддинга — только хеш кадра."""
    svc.verify(load("e-1001"))
    row = svc.audit.read_all()[0]
    blob = json.dumps(row)
    assert "embedding" not in blob
    assert len(row["frame_sha256"]) == 32


# ------------------------------------------------------ деградация / offline
def test_offline_uses_stricter_threshold():
    t = Thresholds()
    assert t.offline_match_allow > t.match_allow
