"""
结构化日志 + 请求追踪

统一日志格式，方便后续接入 Prometheus / Grafana。
"""

import logging
import sys


def setup_logging(level: str = "INFO"):
    """配置网关日志"""
    fmt = "%(asctime)s | %(name)-24s | %(levelname)-7s | %(message)s"
    datefmt = "%H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        stream=sys.stdout,
    )

    # 降低第三方库日志级别
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
