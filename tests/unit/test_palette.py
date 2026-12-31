from itertools import combinations

import pytest

from ctpa_triage.demo.palette import (
    ALL_LAYERS,
    ANATOMY,
    BY_KEY,
    OUTCOMES,
    VISION,
    distance,
    hex_color,
    simulate,
)


@pytest.mark.parametrize("vision", VISION)
def test_outcome_colours_stay_apart_for_every_vision(vision: str) -> None:
    for first, second in combinations(OUTCOMES, 2):
        assert distance(first.color, second.color, vision) > 35, (first.key, second.key, vision)


@pytest.mark.parametrize("vision", VISION)
def test_clots_stand_out_from_the_muted_anatomy(vision: str) -> None:
    for clot in OUTCOMES:
        for tissue in ANATOMY:
            assert distance(clot.color, tissue.color, vision) > 35, (clot.key, tissue.key, vision)


def test_arteries_and_veins_differ_and_helpers_work() -> None:
    assert distance(BY_KEY["arteries"].color, BY_KEY["veins"].color) > 20
    assert hex_color((60, 240, 170)) == "#3cf0aa"
    assert simulate((255, 255, 255), "normal")[0] == pytest.approx(100, abs=0.5)
    assert len({layer.key for layer in ALL_LAYERS}) == len(ALL_LAYERS)
    assert len({layer.cue for layer in OUTCOMES}) == 3
