"""
Structured logging setup with console + file handlers.
Call setup_logging() once at startup, then use logging.getLogger(__name__) everywhere.
"""

__all__ = ["setup_logging", "ProgressLogger"]

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = "outputs/logs",
    log_filename: Optional[str] = None,
    fmt: str = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
) -> logging.Logger:
    """
    Configure root logger with console and optional file output.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).
        log_dir: Directory for log files. None disables file logging.
        log_filename: Custom log filename. Defaults to timestamped name.
        fmt: Log message format string.

    Returns:
        Configured root logger.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Remove existing handlers to avoid duplicate output on re-init
    root.handlers.clear()

    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    # ── Console handler ──
    import sys

    if sys.platform == "win32":
        import codecs

        sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, "strict")
        sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, "strict")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(numeric_level)
    console.setFormatter(formatter)
    root.addHandler(console)

    # ── File handler ──
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        if log_filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_filename = f"run_{ts}.log"
        file_handler = logging.FileHandler(log_path / log_filename, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Silence overly verbose third-party loggers
    for noisy in ("transformers", "urllib3", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root.info(f"Logging initialised — level={level}")
    return root


class ProgressLogger:
    """
    Thin wrapper that logs progress at regular intervals without spamming.

    Usage:
        plog = ProgressLogger(total=1000, logger=logger, every=100)
        for i, item in enumerate(items):
            plog.step(i, loss=0.42)
    """

    def __init__(
        self,
        total: int,
        logger: logging.Logger,
        every: int = 10,
        prefix: str = "",
    ) -> None:
        self.total = total
        self.logger = logger
        self.every = every
        self.prefix = prefix

    def step(self, current: int, **metrics) -> None:
        if current % self.every == 0 or current == self.total - 1:
            pct = 100.0 * (current + 1) / self.total
            metric_str = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            msg = f"{self.prefix}[{current + 1}/{self.total}] {pct:.1f}%"
            if metric_str:
                msg += f"  {metric_str}"
            self.logger.info(msg)
