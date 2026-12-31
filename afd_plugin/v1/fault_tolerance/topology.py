# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The launcher sends only this service's assignment."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _LocalTarget(_Record):
    host: str = Field(min_length=1, pattern=r"^[^\s/]+$")
    port: StrictInt = Field(ge=1, le=65535)
    num_attention_ranks: StrictInt = Field(gt=0)
    num_ffn_ranks: StrictInt = Field(gt=0)


class AttentionTarget(_LocalTarget):
    dp_rank_offset: StrictInt = Field(ge=0)


class FFNTarget(_LocalTarget):
    ep_rank_offset: StrictInt = Field(ge=0)


class TargetTopology(_Record):
    change_id: UUID
    target: AttentionTarget | FFNTarget | None
    pause: StrictBool = True
