"""Генерация синтетических демо-данных.

РЕАЛЬНЫХ ЛИЦ В РЕПОЗИТОРИИ НЕТ И БЫТЬ НЕ ДОЛЖНО. По условию задания собирать
биометрию нельзя, поэтому «лица» — это детерминированные синтетические паттерны:
у каждой личности свой сид, из него растёт своя текстура. Пиксельный дескриптор
из poc/vision.py на таких данных ведёт себя качественно так же, как настоящая
модель на настоящих лицах: одна личность — высокое сходство, разные — низкое.

Генерируются 5 событий, ровно соответствующих референсным кейсам из ТЗ.
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poc import vision  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = os.path.join(ROOT, "demo", "frames")
EVENTS = os.path.join(ROOT, "demo", "events")
H, W = 200, 160


def _smooth(a: np.ndarray, k: int = 9) -> np.ndarray:
    """Простое усреднение скользящим окном: убирает высокочастотный шум, чтобы
    синтетика не выглядела как белый шум и не ломала детектор муара."""
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    out = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
    return out[:a.shape[0], :a.shape[1]]


def identity_pattern(seed: int) -> np.ndarray:
    """«Лицо» личности: гладкая текстура + овал головы."""
    rng = np.random.default_rng(seed)
    base = _smooth(rng.random((H, W)).astype(np.float32), 11)
    base = (base - base.min()) / (np.ptp(base) + 1e-9)
    yy, xx = np.mgrid[0:H, 0:W]
    oval = (((yy - H * 0.5) / (H * 0.42)) ** 2 + ((xx - W * 0.5) / (W * 0.36)) ** 2)
    head = np.clip(1.2 - oval, 0, 1)
    img = 0.22 + 0.62 * base * head + 0.10 * head
    return np.clip(img, 0, 1).astype(np.float32)


def blend(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    return np.clip(a * (1 - w) + b * w, 0, 1)


def add_noise(img, rng, s=0.012):
    return np.clip(img + rng.normal(0, s, img.shape), 0, 1).astype(np.float32)


def add_backlight(img):
    """Контровый свет: пересвеченный верх, проваленный низ."""
    g = np.linspace(0.55, -0.22, H)[:, None].astype(np.float32)
    return np.clip(img + g, 0, 1)


def add_mask(img):
    """Маска: нижняя треть лица становится почти однотонной."""
    out = img.copy()
    y0 = int(H * 0.60)
    out[y0:, :] = 0.55
    return out


def add_moire(img, period=4.0, amp=0.10):
    """Муар от экрана телефона: регулярная сетка — то, что ловит liveness."""
    yy, xx = np.mgrid[0:H, 0:W]
    grid = np.sin(2 * np.pi * yy / period) * np.sin(2 * np.pi * xx / period)
    return np.clip(img + amp * grid, 0, 1).astype(np.float32)


def save(img: np.ndarray, path: str) -> None:
    Image.fromarray((img * 255).astype(np.uint8)).save(path)


def main() -> None:
    os.makedirs(FRAMES, exist_ok=True)
    os.makedirs(EVENTS, exist_ok=True)
    rng = np.random.default_rng(7)
    enc = vision.FaceEncoder()

    # ---------------- галерея ----------------
    # emp-4821 и emp-4822 сделаны намеренно похожими: это демонстрирует, зачем
    # нужен margin_to_second_best. В реальной базе на 200k лиц такие пары есть.
    ids = ["emp-4821", "emp-4822"] + ["emp-49%02d" % i for i in range(3, 21)]
    patterns = {}
    patterns["emp-4821"] = identity_pattern(101)
    patterns["emp-4822"] = blend(patterns["emp-4821"], identity_pattern(102), 0.55)
    for i, eid in enumerate(ids[2:]):
        patterns[eid] = identity_pattern(200 + i)
    # e-1005: сотрудник уволен вчера. В ЦЕНТРЕ он отозван, но edge-кеш устарел
    # на 4 часа и об этом ещё не знает -> revoked=False именно здесь.
    patterns["emp-4899"] = identity_pattern(999)
    ids.append("emp-4899")

    employees = []
    for eid in ids:
        img = patterns[eid]
        det = vision.detect_face(img)
        emb = enc.encode(img, det)
        employees.append({
            "employee_id": eid,
            "display_name": "Сотрудник " + eid.split("-")[1],
            "revoked": False,          # см. комментарий про emp-4899 выше
            "embedding": [round(float(x), 6) for x in emb],
        })
        save(img, os.path.join(FRAMES, "enroll_%s.png" % eid))

    built = datetime.now(timezone.utc) - timedelta(minutes=5)
    with open(os.path.join(ROOT, "demo", "employees.json"), "w", encoding="utf-8") as f:
        json.dump({
            "version": "gallery-2026-07-31-001",
            "built_at": built.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "site_id": "campus-msk",
            "employees": employees,
        }, f, ensure_ascii=False, indent=1)

    # ---------------- события ----------------
    specs = [
        # (event_id, gate, cam, время, кадр, metadata)
        ("e-1001", "gate-2", "cam-2a", "08:52:14",
         add_noise(patterns["emp-4821"], rng),
         {"direction": "in", "illumination": "normal", "edge_node": "edge-gate-2",
          "network": "online"}),

        ("e-1002", "gate-1", "cam-1b", "08:57:41",
         add_mask(add_backlight(add_noise(patterns["emp-4903"], rng))),
         {"direction": "in", "illumination": "backlight", "occlusion_hint": "mask",
          "edge_node": "edge-gate-1", "network": "online"}),

        ("e-1003", "gate-3", "cam-3a", "09:03:07",
         add_moire(add_noise(patterns["emp-4821"], rng)),
         {"direction": "in", "illumination": "normal", "edge_node": "edge-gate-3",
          "network": "online"}),

        ("e-1004", "gate-2", "cam-2b", "09:05:22",
         add_noise(blend(patterns["emp-4821"], patterns["emp-4822"], 0.5), rng, 0.02),
         {"direction": "in", "illumination": "dim", "head_pose_hint": "yaw_30",
          "edge_node": "edge-gate-2", "network": "online"}),

        ("e-1005", "gate-1", "cam-1a", "09:11:58",
         add_noise(patterns["emp-4899"], rng),
         {"direction": "in", "illumination": "normal", "edge_node": "edge-gate-1",
          "network": "offline", "cache_age_minutes": 240,
          "note": "сотрудник уволен вчера, отзыв доступа мог не доехать до edge-кеша"}),
    ]

    for eid, gate, cam, tm, img, meta in specs:
        fp = os.path.join(FRAMES, "%s.png" % eid)
        save(img, fp)
        ev = {
            "event_id": eid,
            "gate_id": gate,
            "camera_id": cam,
            "captured_at": "2026-07-31T%sZ" % tm,
            "frame_uri": "file://demo/frames/%s.png" % eid,
            "metadata": meta,
        }
        with open(os.path.join(EVENTS, "%s.json" % eid), "w", encoding="utf-8") as f:
            json.dump(ev, f, ensure_ascii=False, indent=1)

    print("сгенерировано: %d сотрудников, %d событий" % (len(employees), len(specs)))


if __name__ == "__main__":
    main()
