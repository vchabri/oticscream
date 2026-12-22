#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare the isotropic kriging metamodel with and without the normalization of the
secondary inputs (secondary_normalization flag), on the same learning/validation
split, for several seeds.

Usage: python benchmarks/coverage_normalization.py [seed ...]
"""
import os
import sys
import time as tm
from pathlib import Path

import numpy as np
import pandas as pd
import openturns as ot
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oticscream import Icscream  # noqa: E402

FRIEDMAN_FORMULA = (
    "var a[5] := {5.0, 20.0, 8.0, 5.0, 1.5};"
    "var X[15] := {" + ",".join("X%d" % i for i in range(1, 16)) + "};"
    "var sumsquares :=0;"
    "for (var i :=6; i<=15; i+=1) {sumsquares += (15-i+1)^2};"
    "var sumrest :=0;"
    "for (var i :=6; i<=15; i+=1) {sumrest += (15-i+1)*(X[i-1] - 0.5)};"
    "var rest := a[4]/sqrt(sumsquares) * sqrt(12)*sumrest;"
    "var sinterm := a[0] * sin(6*pi_*X1^(5/2)*(X2 - 0.5));"
    "Y := sinterm + a[1]*(X3 - 0.5)^2 + a[2]*X4 + a[3]*X5 + rest;"
)
INPUT_NAMES = ["X%d" % i for i in range(1, 21)]
PENALIZED = INPUT_NAMES[:5]
ALEATORY = INPUT_NAMES[5:]
NSIM = 250
N_PERM = 200
TEST_RATIO = 0.2
SEEDS = [int(s) for s in sys.argv[1:]] or [0]
# HETERO=1 gives each input a different order of magnitude (1 to 1e4)
HETERO = os.environ.get("HETERO") == "1"
SCALING = 10.0 ** np.array([j % 5 for j in range(20)]) if HETERO else np.ones(20)


def coverage_and_q2(icscream, z):
    x_val = icscream._x_validation
    y_val = icscream._y_validation
    mean = np.array(icscream._kriging_metamodel(x_val)).flatten()
    cond_cov = ot.GaussianProcessConditionalCovariance(icscream._kriging_result)
    var = np.array(cond_cov.getConditionalMarginalVariance(x_val)).flatten()
    residuals = np.array(y_val).flatten() - mean
    inside = np.abs(residuals) <= z * np.sqrt(var)
    validation = ot.MetaModelValidation(y_val, icscream._kriging_metamodel(x_val))
    return float(np.mean(inside)), float(validation.computeR2Score()[0])


def run_seed(seed):
    ot.RandomGenerator.SetSeed(seed)
    input_sample = ot.JointDistribution([ot.Uniform(0.0, 1.0)] * 20).getSample(NSIM)
    input_sample.setDescription(INPUT_NAMES)
    output_sample = ot.SymbolicFunction(INPUT_NAMES, ["Y"], FRIEDMAN_FORMULA)(input_sample)
    output_sample.setDescription(["Y"])
    dfx = pd.DataFrame(np.array(input_sample), columns=INPUT_NAMES)
    if HETERO:
        dfx = dfx * SCALING

    rows = []
    for label, normalization in [("range-normalized", True), ("isotropic (current)", False)]:
        ot.RandomGenerator.SetSeed(seed)
        ic = Icscream(
            df_penalized=dfx[PENALIZED],
            df_aleatory=dfx[ALEATORY],
            df_output=output_sample.asDataFrame(),
            n_perm=N_PERM,
            secondary_normalization=normalization,
        )
        ic.perform_GSA_study()
        ic.perform_TSA_study()
        ic.aggregate_pvalues_and_sort_variables()
        ic.build_explanatory_variables()
        ic.build_kriging_data()
        ic.build_train_and_validation_sets_by_greedy_support_points(test_ratio=TEST_RATIO)
        ic.setup_trend_and_covariance_models()
        t0 = tm.time()
        algo = ic.build_and_run_kriging_metamodel(nsample_multistart=10)
        elapsed = tm.time() - t0
        coverage, q2 = coverage_and_q2(ic, norm.ppf(0.975))
        loglik = algo.getResult().getOptimalLogLikelihood()
        rows.append((label, seed, loglik, q2, coverage, elapsed))
    return rows


def main():
    print("heterogeneous input ranges:", HETERO, "| scaling factors:", SCALING)
    rows = []
    for seed in SEEDS:
        rows += run_seed(seed)
    table = pd.DataFrame(rows, columns=["model", "seed", "loglik", "Q2", "coverage_95", "time_s"])
    print(table.to_string(index=False))
    print()
    print(table.groupby("model")[["loglik", "Q2", "coverage_95", "time_s"]].mean().to_string())


if __name__ == "__main__":
    main()
