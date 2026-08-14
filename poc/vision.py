"""CV-часть горячего пути: детекция -> качество -> liveness -> эмбеддинг.

ЧТО ЗДЕСЬ РЕАЛЬНОЕ, А ЧТО ЗАГЛУШКА (важно для проверки):

| шаг        | в PoC                                            | в целевой системе                          |
|------------|--------------------------------------------------|--------------------------------------------|
| детекция   | ЗАГЛУШКА: поиск самой контрастной области        | SCRFD / RetinaFace (ONNX, TensorRT на edge)|
| качество   | РЕАЛЬНО: резкость (Лаплас), экспозиция, контраст,| та же формула + модель качества, обученная |
|            | доля перекрытия                                  | на отказах реальной проходной              |
| liveness   | РЕАЛЬНО (игрушечно): энергия периодических       | пассивная CNN + стерео-глубина с 2 камер   |
|            | частот в спектре = муар экрана/печати            | + NIR-модуль                               |
| эмбеддинг  | ЗАГЛУШКА: нормализованный пиксельный дескриптор  | ArcFace/AdaFace (512-d), обучена на млн лиц|

Пиксельный дескриптор честно работает на синтетике: одинаковые «лица» дают
высокое косинусное сходство, разные — низкое. Но у него нет инвариантности к
позе и освещению — именно поэтому в целевой системе нужна настоящая модель.
Подмена одного класса `FaceEncoder` не меняет остальной пайплайн.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image

EMBED_DIM = 256
_GRID = 16  # 16x16 = 256 признаков


# --------------------------------------------------------------------------- #
# загрузка кадра
# --------------------------------------------------------------------------- #
def load_frame(frame_uri: str) -> np.ndarray:
    """Читает кадр по URI. Поддержан только file:// — в целевой системе кадр
    вообще не путешествует по URI, он живёт в памяти edge-узла (см. privacy)."""
    path = frame_uri[len("file://"):] if frame_uri.startswith("file://") else frame_uri
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0


# --------------------------------------------------------------------------- #
# 1. детекция (ЗАГЛУШКА)
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    found: bool
    bbox: Optional[Tuple[int, int, int, int]] = None   # x0, y0, x1, y1
    area_ratio: float = 0.0


def detect_face(gray: np.ndarray) -> Detection:
    """ЗАГЛУШКА детектора: берём центральную область и проверяем, что там есть
    структура (дисперсия выше фона). Реальный детектор возвращает bbox + 5 точек
    для alignment; здесь alignment опущен как не влияющий на демонстрируемый
    сценарий (см. docs/ml.md)."""
    h, w = gray.shape
    y0, y1 = int(h * 0.15), int(h * 0.90)
    x0, x1 = int(w * 0.20), int(w * 0.80)
    roi = gray[y0:y1, x0:x1]
    # «Лицо есть», если в центре достаточно структуры по сравнению с краями
    border = np.concatenate([gray[:y0].ravel(), gray[y1:].ravel()])
    center_var = float(roi.var())
    border_var = float(border.var()) if border.size else 0.0
    found = center_var > 1e-4 and center_var >= border_var * 0.35
    if not found:
        return Detection(found=False)
    return Detection(True, (x0, y0, x1, y1), (x1 - x0) * (y1 - y0) / float(h * w))


# --------------------------------------------------------------------------- #
# 2. качество кадра (РЕАЛЬНО)
# --------------------------------------------------------------------------- #
@dataclass
class Quality:
    score: float
    sharpness: float
    exposure: float
    contrast: float
    occlusion: float


def _laplacian_var(a: np.ndarray) -> float:
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def assess_quality(gray: np.ndarray, det: Detection) -> Quality:
    """Качество считается ТОЛЬКО по области лица — фон не должен влиять.
    Каждая компонента в [0,1], итог — минимум (узкое место определяет годность,
    а не среднее: размытый кадр не спасается хорошей экспозицией)."""
    x0, y0, x1, y1 = det.bbox
    roi = gray[y0:y1, x0:x1]

    sharp = min(1.0, _laplacian_var(roi) / 0.0015)          # резкость
    mean = float(roi.mean())
    expo = float(np.clip(1.0 - abs(mean - 0.5) / 0.42, 0, 1))  # экспозиция
    contrast = min(1.0, float(roi.std()) / 0.16)

    # перекрытие: доля почти однотонных строк в нижней половине (маска/шарф)
    lower = roi[roi.shape[0] // 2:]
    flat_rows = float((lower.std(axis=1) < 0.035).mean())
    occl = 1.0 - flat_rows

    return Quality(round(min(sharp, expo, contrast, occl), 4),
                   round(sharp, 4), round(expo, 4), round(contrast, 4), round(occl, 4))


# --------------------------------------------------------------------------- #
# 3. liveness / anti-spoofing (РЕАЛЬНО, но игрушечно)
# --------------------------------------------------------------------------- #
def liveness_score(gray: np.ndarray, det: Detection) -> float:
    """Детектор муара: экран и печать дают регулярную сетку, которая видна как
    узкие пики в спектре на средних/высоких частотах. Живое лицо такой
    регулярности не имеет.

    ЭТО НЕ ЗАМЕНА production-liveness. Реальный спуф-детектор — пассивная CNN
    (текстура, блики, границы устройства) + стерео-глубина с двух камер
    проходной + NIR. Здесь показан только контур: liveness — отдельный шаг,
    который может ветвить решение в deny, минуя матчинг.
    """
    x0, y0, x1, y1 = det.bbox
    roi = gray[y0:y1, x0:x1]
    roi = roi - roi.mean()
    spec = np.abs(np.fft.fftshift(np.fft.fft2(roi)))
    h, w = spec.shape
    cy, cx = h // 2, w // 2
    # Полоса задаётся в НОРМИРОВАННЫХ частотах (доля от Найквиста по каждой оси).
    # В абсолютных пикселях легко промахнуться мимо искомой частоты на кадрах
    # разного размера — так и было в первой версии: пик муара с периодом 4 px
    # оказывался за верхней границей кольца, и детектор его не видел.
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt(((yy - cy) / (h / 2.0)) ** 2 + ((xx - cx) / (w / 2.0)) ** 2)
    band = spec[(r > 0.15) & (r < 0.98)]
    if band.size == 0:
        return 1.0
    # Муар даёт узкие симметричные пики: максимум резко отрывается от медианы.
    peak_ratio = float(band.max() / (np.median(band) + 1e-8))
    # калибровка по демо-набору: ~30 -> живое (1.0), ~90 -> экран (0.0)
    return float(np.clip(1.0 - (peak_ratio - 30.0) / 60.0, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# 4. эмбеддинг (ЗАГЛУШКА)
# --------------------------------------------------------------------------- #
class FaceEncoder:
    """Интерфейс, который в целевой системе реализует ArcFace/AdaFace через ONNX.

    Заглушка: область лица приводится к 16x16, локально нормализуется по яркости
    и контрасту (грубая инвариантность к освещению) и L2-нормируется.
    """

    dim = EMBED_DIM
    name = "mock-pixel-descriptor-v1"

    def encode(self, gray: np.ndarray, det: Detection) -> np.ndarray:
        x0, y0, x1, y1 = det.bbox
        roi = Image.fromarray((gray[y0:y1, x0:x1] * 255).astype(np.uint8))
        small = np.asarray(roi.resize((_GRID, _GRID), Image.BILINEAR), dtype=np.float32) / 255.0
        # Высокочастотная фильтрация: вычитаем локальное среднее. Без неё дескриптор
        # описывает общую форму головы и освещение — одинаковые у всех людей, и все
        # эмбеддинги схлопываются в один. Настоящая face-модель решает ту же задачу
        # обучением на миллионах лиц; здесь это делается явным high-pass.
        small = small - _box_blur(small, 3)
        small = (small - small.mean()) / (small.std() + 1e-6)
        v = small.ravel().astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


def _box_blur(a: np.ndarray, k: int) -> np.ndarray:
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    out = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / float(k * k)
    return out[:a.shape[0], :a.shape[1]]
