import numpy as np
import pytest

from oticscream.oticscream import get_indices


class _Design:
    def __init__(self, candidates):
        self._candidate_set = np.asarray(candidates).tolist()


@pytest.fixture
def candidates():
    return np.random.default_rng(0).uniform(size=(200, 2))


def test_exact_subset_returns_its_indices(candidates):
    design = _Design(candidates)
    assert get_indices(design, candidates[[3, 10, 42]].tolist()) == [3, 10, 42]


def test_order_of_sample_is_preserved(candidates):
    design = _Design(candidates)
    assert get_indices(design, candidates[[42, 3, 10]].tolist()) == [42, 3, 10]


def test_point_perturbed_within_tolerance_is_matched(candidates):
    design = _Design(candidates)
    perturbed = candidates[[3, 10]] * (1.0 + 1.0e-15)
    assert get_indices(design, perturbed.tolist()) == [3, 10]


def test_point_outside_tolerance_is_rejected(candidates):
    design = _Design(candidates)
    shifted = candidates[[3]] + 1.0e-6
    with pytest.raises(ValueError, match="not in the candidate set"):
        get_indices(design, shifted.tolist())


def test_duplicate_candidates_are_reported(candidates):
    design = _Design(np.vstack([candidates, candidates[[5]]]))
    with pytest.raises(ValueError, match="duplicates"):
        get_indices(design, candidates[[5]].tolist())


def test_non_two_dimensional_sample_is_rejected(candidates):
    design = _Design(candidates)
    with pytest.raises(ValueError, match="Not a sample"):
        get_indices(design, [0.1, 0.2])
