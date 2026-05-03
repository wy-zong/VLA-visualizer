from __future__ import annotations

import logging
from pathlib import Path


LOG_PATH = Path("runs") / "backend.log"


def configure_logging() -> logging.Logger:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vla_visualizer")
    logger.setLevel(logging.INFO)
    logger.propagate = True

    if not any(isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == LOG_PATH.resolve() for handler in logger.handlers):
        handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)

    return logger


def tail_log(lines: int = 200) -> list[str]:
    if not LOG_PATH.exists():
        return []
    count = max(1, min(int(lines), 2000))
    with LOG_PATH.open("r", encoding="utf-8", errors="replace") as handle:
        content = handle.readlines()
    return [line.rstrip("\n") for line in content[-count:]]
