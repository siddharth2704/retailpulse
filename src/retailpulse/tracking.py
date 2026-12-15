"""Optional MLflow logging. Every question becomes one run; failures here never break an answer."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from retailpulse.config import Settings

log = logging.getLogger(__name__)


class RunLogger:
    def __init__(self, mlflow: Any | None) -> None:
        self._m = mlflow

    def params(self, values: dict[str, Any]) -> None:
        if self._m:
            self._safe(self._m.log_params, {k: str(v)[:500] for k, v in values.items()})

    def metrics(self, values: dict[str, float]) -> None:
        if self._m:
            self._safe(self._m.log_metrics, values)

    def text(self, content: str, name: str) -> None:
        if self._m:
            self._safe(self._m.log_text, content, name)

    def json(self, obj: Any, name: str) -> None:
        self.text(json.dumps(obj, indent=2, default=str), name)

    @staticmethod
    def _safe(fn: Any, *args: Any) -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            log.warning("MLflow logging failed: %s", e)


@contextmanager
def track(settings: Settings, run_name: str, nested: bool = False) -> Iterator[RunLogger]:
    if not settings.tracking:
        yield RunLogger(None)
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_uri)
        mlflow.set_experiment(settings.experiment)
        run = mlflow.start_run(run_name=run_name, nested=nested)
    except Exception as e:  # noqa: BLE001
        log.warning("MLflow unavailable, continuing without tracking: %s", e)
        yield RunLogger(None)
        return
    try:
        yield RunLogger(mlflow)
    finally:
        mlflow.end_run()
        del run
