import numpy as np
import openturns as ot
import pandas as pd
import pytest

from oticscream import Icscream, build_EnergyDistance_pdkernel


@pytest.fixture(scope="module")
def data():
    ot.RandomGenerator.SetSeed(0)
    dimension = 8
    sample = ot.JointDistribution([ot.Uniform(0.0, 1.0)] * dimension).getSample(50)
    names = ["X%d" % i for i in range(1, dimension + 1)]
    sample.setDescription(names)
    output = ot.Sample([[x[0] + 0.5 * x[1]] for x in sample])
    output.setDescription(["Y"])
    return pd.DataFrame(np.array(sample), columns=names), output


def _make(data, covariance_collection, n_perm=10):
    dfx, output = data
    return Icscream(
        df_penalized=dfx.iloc[:, :3],
        df_aleatory=dfx.iloc[:, 3:],
        df_output=output.asDataFrame(),
        covariance_collection=covariance_collection,
        n_perm=n_perm,
    )


@pytest.mark.parametrize("mode", ["EnergyDistance", "SquaredExponential"])
def test_output_kernel_is_energy_distance_on_filtered_output(data, mode):
    _, output = data
    ic = _make(data, mode)
    ic.perform_TSA_study()
    filtered = ic._TSA_study.getFilterFunction()(output)
    kernel = ic._TSA_study.getCovarianceModelCollection()[-1]
    expected = build_EnergyDistance_pdkernel(filtered)
    np.testing.assert_allclose(
        np.array(kernel.discretize(filtered)), np.array(expected.discretize(filtered))
    )
    # The kernel is not degenerate on the filtered output
    assert np.array(kernel.discretize(filtered)).std() > 0.0


def test_user_provided_output_kernel_is_replaced_by_energy_distance(data):
    _, output = data
    dimension = data[0].shape[1]
    kernels = [ot.MaternModel([1.0], [1.0], 2.5) for _ in range(dimension + 1)]
    ic = _make(data, kernels)
    ic.perform_TSA_study()
    filtered = ic._TSA_study.getFilterFunction()(output)
    kernel = ic._TSA_study.getCovarianceModelCollection()[-1]
    expected = build_EnergyDistance_pdkernel(filtered)
    np.testing.assert_allclose(
        np.array(kernel.discretize(filtered)), np.array(expected.discretize(filtered))
    )


def test_input_kernels_are_unchanged(data):
    ic = _make(data, "EnergyDistance")
    input_kernels = list(ic._covariance_collection[:-1])
    ic.perform_TSA_study()
    tsa_kernels = list(ic._TSA_study.getCovarianceModelCollection())[:-1]
    for original, used in zip(input_kernels, tsa_kernels):
        np.testing.assert_allclose(
            np.array(original.discretize(ic._sample_input.getMarginal(0))),
            np.array(used.discretize(ic._sample_input.getMarginal(0))),
        )


def test_stored_collection_is_not_modified(data):
    _, output = data
    ic = _make(data, "EnergyDistance")
    stored_output_kernel = ic._covariance_collection[-1]
    before = np.array(stored_output_kernel.discretize(output))
    ic.perform_TSA_study()
    after = np.array(ic._covariance_collection[-1].discretize(output))
    np.testing.assert_allclose(before, after)
