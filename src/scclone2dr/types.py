# scClone2DR
#
# Copyright (C) 2026 Quentin Duchemin
# Computational Biology Group, ETH Zurich (ETHZ)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see:
# https://www.gnu.org/licenses/gpl-3.0.html


from enum import Enum
# ---------------------------------------------------------------------------
# Mode enumerations
# ---------------------------------------------------------------------------

class NuMode(str, Enum):
    """Pre-assay (nu) effect parameterisation."""
    FIXED            = "fixed"
    NOISE_CORRECTION = "noise_correction"


class ThetaMode(str, Enum):
    """Overdispersion parameterisation."""
    NO_OVERDISPERSION    = "no_overdispersion"
    EQUAL                = "equal"
    SHARED               = "shared"
    NOT_SHARED_COUPLED   = "not shared coupled"
    NOT_SHARED_DECOUPLED = "not shared decoupled"
