# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Held-out loss per domain: ``DomainValidator`` runs the stock validator once per named data loader."""

import logging
from dataclasses import dataclass, field, replace
from typing import Any

from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.validate import Validator

logger = logging.getLogger(__name__)


class _Capture:
    """Stands in for the metrics processor during one domain's pass."""

    def __init__(self) -> None:
        self.ntokens_since_last_log = 0
        self.loss: float | None = None

    def log_validation(
        self, loss: float, step: int, extra_metrics: dict[str, Any] | None = None
    ) -> None:
        del step, extra_metrics
        self.loss = loss


class DomainValidator(Validator):
    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        domains: dict[str, BaseDataLoader.Config] = field(default_factory=dict)
        """Name -> data loader of that domain's held-out set."""

        domain_steps: dict[str, int] = field(default_factory=dict)
        """Name -> validation steps (default: ``steps``)."""

    def validate(self, model_parts, step: int) -> None:
        real, base_dl, base_steps = (
            self.metrics_processor,
            self.dl_config,
            self.config.steps,
        )
        losses: dict[str, float] = {}
        tokens = 0
        try:
            for name, dl in self.config.domains.items():
                steps = self.config.domain_steps.get(name, base_steps)
                capture = _Capture()
                self.metrics_processor = capture
                self.config.steps = steps
                self.dl_config = replace(dl, repeat=steps != -1)
                super().validate(model_parts, step)
                assert capture.loss is not None
                losses[name] = capture.loss
                tokens += capture.ntokens_since_last_log
        finally:
            self.metrics_processor, self.dl_config, self.config.steps = (
                real,
                base_dl,
                base_steps,
            )
        real.ntokens_since_last_log += tokens
        logger.info(
            "validate step: %d  " % step
            + "  ".join(f"{k}_loss: {v:.4f}" for k, v in losses.items())
        )
        real.log_validation(
            loss=sum(losses.values()) / len(losses),
            step=step,
            extra_metrics={
                f"validation_metrics/{k}_loss": v for k, v in losses.items()
            },
        )
