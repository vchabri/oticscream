import numpy as np
import openturns as ot
import pandas as pd

from oticscream import Icscream


def _make(secondary_normalization=True):
    df = pd.DataFrame(np.zeros((2, 3)), columns=["p", "a1", "a2"])
    ic = Icscream(
        df_penalized=df[["p"]],
        df_aleatory=df[["a1", "a2"]],
        df_output=df[["p"]],
        secondary_normalization=secondary_normalization,
    )
    ic._X_Explanatory = ["A", "B"]
    ic._X_Secondary_Influential_Inputs_after_aggregation = ["C", "D"]
    learn = ot.Sample([[1.0, 2.0, 0.0, 10.0], [2.0, 3.0, 2.0, 30.0], [3.0, 5.0, 1.0, 20.0]])
    validation = ot.Sample([[0.0, 0.0, 0.5, 15.0]])
    ic._x_learn = learn
    ic._x_validation = validation
    return ic


def test_secondary_columns_are_scaled_by_inverse_range():
    ic = _make()
    ic._set_secondary_normalization()
    np.testing.assert_allclose(ic._kriging_scaling, [1.0, 1.0, 0.5, 0.05])


def test_only_secondary_columns_are_scaled():
    ic = _make()
    ic._set_secondary_normalization()
    scaled = np.array(ic._to_kriging_space(ic._x_learn))
    original = np.array(ic._x_learn)
    np.testing.assert_allclose(scaled[:, :2], original[:, :2])
    np.testing.assert_allclose(scaled[:, 2], [0.0, 1.0, 0.5])
    np.testing.assert_allclose(scaled[:, 3], [0.0, 1.0, 0.5])
    assert scaled[:, 2].min() >= 0.0 and scaled[:, 2].max() <= 1.0
    assert scaled[:, 3].min() >= 0.0 and scaled[:, 3].max() <= 1.0


def test_description_is_preserved():
    ic = _make()
    ic._x_learn.setDescription(["A", "B", "C", "D"])
    ic._set_secondary_normalization()
    assert list(ic._to_kriging_space(ic._x_learn).getDescription()) == ["A", "B", "C", "D"]


def test_disabled_normalization_leaves_sample_unchanged():
    ic = _make(secondary_normalization=False)
    ic._set_secondary_normalization()
    assert ic._kriging_scaling is None
    np.testing.assert_allclose(np.array(ic._to_kriging_space(ic._x_learn)), np.array(ic._x_learn))


def test_constant_secondary_column_is_left_unscaled():
    ic = _make()
    ic._x_learn = ot.Sample([[1.0, 2.0, 0.0, 10.0], [2.0, 3.0, 0.0, 30.0]])
    ic._set_secondary_normalization()
    np.testing.assert_allclose(ic._kriging_scaling, [1.0, 1.0, 1.0, 0.05])
    np.testing.assert_allclose(ic._kriging_offset, [0.0, 0.0, 0.0, 0.5])
