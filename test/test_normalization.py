import numpy as np
import openturns as ot
import pandas as pd

from oticscream import Icscream


def _make(input_normalization=True):
    df = pd.DataFrame(np.zeros((2, 3)), columns=["p", "a1", "a2"])
    ic = Icscream(
        df_penalized=df[["p"]],
        df_aleatory=df[["a1", "a2"]],
        df_output=df[["p"]],
        input_normalization=input_normalization,
    )
    ic._X_Explanatory = ["A", "B"]
    ic._X_Secondary_Influential_Inputs_after_aggregation = ["C", "D"]
    learn = ot.Sample([[1.0, 2.0, 0.0, 10.0], [2.0, 3.0, 2.0, 30.0], [3.0, 5.0, 1.0, 20.0]])
    validation = ot.Sample([[1.5, 2.5, 0.5, 15.0]])
    ic._x_learn = learn
    ic._x_validation = validation
    return ic


def test_all_columns_are_scaled_to_unit_range():
    ic = _make()
    ic._set_input_normalization()
    np.testing.assert_allclose(ic._kriging_scaling, [0.5, 1.0 / 3.0, 0.5, 0.05])
    np.testing.assert_allclose(ic._kriging_offset, [0.5, 2.0 / 3.0, 0.0, 0.5])
    scaled = np.array(ic._to_kriging_space(ic._x_learn))
    np.testing.assert_allclose(scaled.min(axis=0), np.zeros(4), atol=1e-12)
    np.testing.assert_allclose(scaled.max(axis=0), np.ones(4), atol=1e-12)


def test_values_within_learning_range_are_in_unit_interval():
    ic = _make()
    ic._set_input_normalization()
    scaled = np.array(ic._to_kriging_space(ic._x_validation))
    for value in scaled[0]:
        assert 0.0 <= value <= 1.0


def test_description_is_preserved():
    ic = _make()
    ic._x_learn.setDescription(["A", "B", "C", "D"])
    ic._set_input_normalization()
    assert list(ic._to_kriging_space(ic._x_learn).getDescription()) == ["A", "B", "C", "D"]


def test_disabled_normalization_leaves_sample_unchanged():
    ic = _make(input_normalization=False)
    ic._set_input_normalization()
    assert ic._kriging_scaling is None
    np.testing.assert_allclose(np.array(ic._to_kriging_space(ic._x_learn)), np.array(ic._x_learn))


def test_constant_column_is_left_unscaled():
    ic = _make()
    ic._x_learn = ot.Sample([[1.0, 2.0, 0.0, 10.0], [2.0, 3.0, 0.0, 30.0]])
    ic._set_input_normalization()
    np.testing.assert_allclose(ic._kriging_scaling[2], 1.0)
    np.testing.assert_allclose(ic._kriging_offset[2], 0.0)
    np.testing.assert_allclose(ic._kriging_scaling[3], 0.05)
