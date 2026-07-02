"""All DTOs must be immutable — the no-shared-mutable-state defense (HLD §8)."""
import dataclasses
import inspect

import pytest

import core.dto as dto_mod
from core.dto import MatchResultDTO
from core.enums import FeatureType


def test_all_core_dtos_are_frozen():
    offenders = []
    for name, obj in inspect.getmembers(dto_mod, inspect.isclass):
        if dataclasses.is_dataclass(obj) and obj.__module__ == dto_mod.__name__:
            if not obj.__dataclass_params__.frozen:
                offenders.append(name)
    assert not offenders, f"non-frozen DTOs: {offenders}"


def test_mutation_raises():
    dto = MatchResultDTO(
        token_id="A", distance=0.1, confidence=0.9,
        matched_template_id=None, feature_type=FeatureType.MFCC, feature_version=1,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        dto.confidence = 0.2          # type: ignore[misc]
