"""Демо-прогон: 5 референсных событий из ТЗ через горячий путь.

Показывает happy path (e-1001 -> allow, турникет открыт) и четыре
risky/fallback пути, ни один из которых турникет не открывает.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from poc.service import AccessService  # noqa: E402

BAR = "=" * 100


def main() -> int:
    if os.path.exists("demo/audit_log.jsonl"):
        os.remove("demo/audit_log.jsonl")

    svc = AccessService()
    print("галерея: %s, версия %s, лиц: %d\n"
          % (svc.gallery.meta.site_id, svc.gallery.meta.version, len(svc.gallery)))

    print(BAR)
    print("%-8s %-14s %-10s %-7s %-7s %-7s %-7s  %s"
          % ("event", "decision", "employee", "score", "margin", "qual", "live", "причина"))
    print(BAR)

    results = []
    for path in sorted(glob.glob("demo/events/*.json")):
        with open(path, "r", encoding="utf-8") as f:
            ev = json.load(f)
        r = svc.verify(ev)
        results.append(r)
        why = ", ".join(x for x in r["reasons"]
                        if x not in ("quality_ok", "liveness_ok", "margin_ok")) or "—"
        print("%-8s %-14s %-10s %-7s %-7s %-7s %-7s  %s" % (
            r["event_id"], r["decision"], r["employee_id"] or "—",
            "%.3f" % r["match_score"] if r["match_score"] is not None else "—",
            "%.3f" % r["margin_to_second_best"] if r["margin_to_second_best"] is not None else "—",
            "%.2f" % r["quality"]["quality_score"],
            "%.2f" % r["quality"]["liveness_score"], why))

    print(BAR)
    print("\nкоманд на открытие турникета: %d (ожидается ровно 1 — только happy path)"
          % svc.turnstile.open_count)

    # --- идемпотентность: повтор того же события ---
    with open("demo/events/e-1001.json", "r", encoding="utf-8") as f:
        again = svc.verify(json.load(f))
    print("повтор e-1001: decision=%s, idempotent_replay=%s, открытий всего=%d"
          % (again["decision"], again.get("idempotent_replay"), svc.turnstile.open_count))

    # --- очередь охраны ---
    print("\nв очереди на ручную проверку: %d" % len(svc.review.pending()))
    for it in svc.review.pending():
        print("  [%s] %s  gate=%s  кандидат=%s  причина: %s"
              % (it.severity, it.event_id, it.gate_id,
                 it.proposed_employee_id or "—", it.reason_text))

    # --- аудит ---
    rows = svc.audit.read_all()
    print("\nзаписей в audit log: %d, цепочка хешей цела: %s"
          % (len(rows), svc.audit.verify_chain()))
    print("латентность p-max: %d мс" % max(r["latency_ms"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
