"""PoC системы распознавания лиц на проходной.

Вертикальный срез горячего пути: кадр -> детекция -> качество -> liveness ->
эмбеддинг -> поиск 1:N -> политика -> турникет -> audit log.
"""
__all__ = ["config", "vision", "gallery", "policy", "audit", "turnstile", "review", "service"]
