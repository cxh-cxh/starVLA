# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Parallel-namespace schema for the LaWAM latent-world dataloader.

The LaWAM dataloader is structurally rewritten from upstream's `gr00t_lerobot/`
dataset (absolute-index HF dataset, near-disjoint robot configs, re-indexed
embodiment tags). Only two pieces of the shared schema genuinely diverge:

- `EmbodimentTag` — LaWAM re-indexes the tag enum (different members/IDs).
- `DatasetMetadata` — carries the divergent `embodiment_tag` field.

Everything else (`StateActionMetadata`, `DatasetStatistics`, `DatasetModalities`,
`LeRobot*`, ...) is byte-for-byte identical to upstream, and the shared
`gr00t_lerobot/transform/` modules assert on the **shared** `StateActionMetadata`
class at runtime. So this module re-exports the shared classes and only overrides
the two truly-divergent definitions. This keeps transform modules shared/additive
while isolating the enum divergence.
"""

from pydantic import BaseModel, Field

# Re-export everything from the shared schema except the two divergent symbols.
from starVLA.dataloader.gr00t_lerobot.schema import (
    DatasetModalities,
    DatasetStatisticalValues,
    DatasetStatistics,
    LeRobotActionMetadata,
    LeRobotModalityField,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
    LeRobotStateMetadata,
    RotationType,
    StateActionMetadata,
    VideoMetadata,
)

from .embodiment_tags import EmbodimentTag

__all__ = [
    "DatasetModalities",
    "DatasetMetadata",
    "DatasetStatisticalValues",
    "DatasetStatistics",
    "EmbodimentTag",
    "LeRobotActionMetadata",
    "LeRobotModalityField",
    "LeRobotModalityMetadata",
    "LeRobotStateActionMetadata",
    "LeRobotStateMetadata",
    "RotationType",
    "StateActionMetadata",
    "VideoMetadata",
]


class DatasetMetadata(BaseModel):
    """Metadata of a trainable dataset (LaWAM variant).

    Diverges from `gr00t_lerobot.schema.DatasetMetadata` only in the
    `embodiment_tag` field, which is typed with the LaWAM `EmbodimentTag` enum.
    `statistics`/`modalities` reuse the shared metadata classes so the shared
    transform modules (which assert on `gr00t_lerobot.schema.StateActionMetadata`)
    keep working unchanged.
    """

    statistics: DatasetStatistics = Field(..., description="Statistics of the dataset")
    modalities: DatasetModalities = Field(..., description="Metadata of the modalities")
    embodiment_tag: EmbodimentTag = Field(..., description="Embodiment tag of the dataset")