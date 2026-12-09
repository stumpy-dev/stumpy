import functools

import mersenne
import naive
import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from stumpy import config, core, rng
from stumpy.stumpi import stumpi

substitution_locations = [(slice(0, 0), 0, -1, slice(1, 3), [0, 3])]
substitution_values = [np.nan, np.inf]


def test_stumpi_int_input():
    with pytest.raises(TypeError):
        stumpi(np.arange(10), 5)


def test_stumpi_self_join():
    m = 3
    zone = int(np.ceil(m / 4))

    with rng.fix_state():
        T = rng.RNG.rand(30)
        stream = stumpi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_
        cmp_left_I = stream.left_I_

        ref_mp = naive.stump(stream.T_, m, exclusion_zone=zone, row_wise=True)
        ref_P = ref_mp[:, 0].astype(np.float64)
        ref_I = ref_mp[:, 1].astype(np.int64)
        ref_left_I = ref_mp[:, 2].astype(np.int64)
        ref_left_P = np.full_like(ref_left_I, np.inf, dtype=np.float64)
        for i, j in enumerate(ref_left_I):
            if j >= 0:
                D = core.mass(stream.T_[i : i + m], stream.T_[j : j + m])
                ref_left_P[i] = D[0]

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

    with rng.fix_state():
        T = rng.RNG.rand(30)
        T = pd.Series(T)
        stream = stumpi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_
        cmp_left_I = stream.left_I_

        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_self_join_egress():
    m = 3

    with rng.fix_state():
        n = 30
        T = rng.RNG.rand(n)

        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

    with rng.fix_state():
        T = rng.RNG.rand(n)
        T = pd.Series(T)

        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


@pytest.mark.parametrize("substitute", substitution_values)
@pytest.mark.parametrize("substitution_locations", substitution_locations)
def test_stumpi_init_nan_inf_self_join(substitute, substitution_locations):
    m = 3
    zone = int(np.ceil(m / 4))

    for substitution_location in substitution_locations:
        with rng.fix_state():
            T = rng.RNG.rand(30)

            if substitution_location == -1:
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute
            stream = stumpi(T, m, egress=False)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            stream.T_[substitution_location] = substitute
            ref_mp = naive.stump(stream.T_, m, exclusion_zone=zone, row_wise=True)
            ref_P = ref_mp[:, 0].astype(np.float64)
            ref_I = ref_mp[:, 1].astype(np.int64)

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)
            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

        with rng.fix_state():
            T = rng.RNG.rand(30)

            if substitution_location == -1:  # pragma: no cover
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute
            T = pd.Series(T)
            stream = stumpi(T, m, egress=False)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            naive.replace_inf(cmp_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)


@pytest.mark.parametrize("substitute", substitution_values)
@pytest.mark.parametrize("substitution_locations", substitution_locations)
def test_stumpi_init_nan_inf_self_join_egress(substitute, substitution_locations):
    m = 3

    for substitution_location in substitution_locations:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)

            if substitution_location == -1:
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute

            ref_mp = naive.stumpi_egress(T, m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = stumpi(T, m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            for i in range(34):
                t = rng.RNG.rand()
                ref_mp.update(t)
                stream.update(t)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_.copy()
                cmp_left_I = stream.left_I_

                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
                npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
                npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        with rng.fix_state():
            T = rng.RNG.rand(n)

            if substitution_location == -1:  # pragma: no cover
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute
            T = pd.Series(T)

            ref_mp = naive.stumpi_egress(T, m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = stumpi(T, m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            for i in range(34):
                t = rng.RNG.rand()
                ref_mp.update(t)
                stream.update(t)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_.copy()
                cmp_left_I = stream.left_I_

                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
                npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
                npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


@pytest.mark.parametrize("substitute", substitution_values)
@pytest.mark.parametrize("substitution_locations", substitution_locations)
def test_stumpi_stream_nan_inf_self_join(substitute, substitution_locations):
    m = 3
    zone = int(np.ceil(m / 4))

    for substitution_location in substitution_locations:
        with rng.fix_state():
            T = rng.RNG.rand(64)

            stream = stumpi(T[:30], m, egress=False)
            if substitution_location == -1:
                substitution_location = T[30:].shape[0] - 1
            T[30:][substitution_location] = substitute
            for t in T[30:]:
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            stream.T_[30:][substitution_location] = substitute
            ref_mp = naive.stump(stream.T_, m, exclusion_zone=zone, row_wise=True)
            ref_P = ref_mp[:, 0].astype(np.float64)
            ref_I = ref_mp[:, 1].astype(np.int64)

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

        with rng.fix_state():
            T = rng.RNG.rand(64)

            stream = stumpi(pd.Series(T[:30]), m, egress=False)
            if substitution_location == -1:  # pragma: no cover
                substitution_location = T[30:].shape[0] - 1
            T[30:][substitution_location] = substitute
            for t in T[30:]:
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            naive.replace_inf(cmp_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)


@pytest.mark.parametrize("substitute", substitution_values)
@pytest.mark.parametrize("substitution_locations", substitution_locations)
def test_stumpi_stream_nan_inf_self_join_egress(substitute, substitution_locations):
    m = 3

    for substitution_location in substitution_locations:
        with rng.fix_state():
            T = rng.RNG.rand(64)
            n = 30

            ref_mp = naive.stumpi_egress(T[:n], m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = stumpi(T[:n], m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            if substitution_location == -1:
                substitution_location = T[30:].shape[0] - 1
            T[n:][substitution_location] = substitute
            for t in T[n:]:
                ref_mp.update(t)
                stream.update(t)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_.copy()
                cmp_left_I = stream.left_I_

                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
                npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
                npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        with rng.fix_state():
            T = rng.RNG.rand(64)

            ref_mp = naive.stumpi_egress(T[:n], m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = stumpi(T[:n], m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            if substitution_location == -1:  # pragma: no cover
                substitution_location = T[n:].shape[0] - 1
            T[n:][substitution_location] = substitute
            for t in T[n:]:
                ref_mp.update(t)
                stream.update(t)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_.copy()
                cmp_left_I = stream.left_I_

                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
                npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
                npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_constant_subsequence_self_join():
    m = 3
    zone = int(np.ceil(m / 4))

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )
        stream = stumpi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        ref_mp = naive.stump(stream.T_, m, exclusion_zone=zone, row_wise=True)
        ref_P = ref_mp[:, 0].astype(np.float64)
        # ref_I = ref_mp[:, 1]

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )
        T = pd.Series(T)
        stream = stumpi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        naive.replace_inf(cmp_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)


def test_stumpi_constant_subsequence_self_join_egress():
    m = 3

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )

        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            # cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            # cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            # ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            # ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )
        T = pd.Series(T)

        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            # cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            # cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            # ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            # ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_identical_subsequence_self_join():
    m = 3
    zone = int(np.ceil(m / 4))

    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical
        stream = stumpi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        ref_mp = naive.stump(stream.T_, m, exclusion_zone=zone, row_wise=True)
        ref_P = ref_mp[:, 0].astype(np.float64)
        # ref_I = ref_mp[:, 1]

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical
        T = pd.Series(T)
        stream = stumpi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        naive.replace_inf(cmp_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)


def test_stumpi_identical_subsequence_self_join_egress():
    m = 3

    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical

        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(
            cmp_left_P, ref_left_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
        )
        # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            # cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            # cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            # ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            # ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(
                cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
            )
            # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(
                cmp_left_P, ref_left_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
            )
            # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical
        T = pd.Series(T)
        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(
            cmp_left_P, ref_left_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
        )
        # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            # cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            # cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            # ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            # ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(
                cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
            )
            # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(
                cmp_left_P, ref_left_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
            )
            # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_identical_subsequence_self_join_egress_issue_1163():
    # See https://github.com/stumpy-dev/stumpy/issues/1163
    m = 3

    state = mersenne.seed_to_state(601565739)
    with rng.fix_state(state):
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical

        ref_mp = naive.stumpi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(
            cmp_left_P, ref_left_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
        )
        # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            # cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            # cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            # ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            # ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(
                cmp_P, ref_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
            )
            # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(
                cmp_left_P, ref_left_P, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
            )
            # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_profile_index_match():
    T_full = rng.RNG.rand(64)
    m = 3
    T_full_subseq = core.rolling_window(T_full, m)
    warm_start = 8

    T_stream = T_full[:warm_start].copy()
    stream = stumpi(T_stream, m, egress=True)
    P = np.full_like(stream.P_, np.inf, dtype=np.float64)
    left_P = np.full_like(stream.left_P_, np.inf, dtype=np.float64)

    n = 0
    for i in range(len(T_stream), len(T_full)):
        t = T_full[i]
        stream.update(t)

        P[:] = np.inf
        indices = np.argwhere(stream.I_ >= 0).flatten()
        P[indices] = naive.distance(
            naive.z_norm(T_full_subseq[indices + n + 1], axis=1),
            naive.z_norm(T_full_subseq[stream.I_[indices]], axis=1),
            axis=1,
        )

        left_P[:] = np.inf
        indices = np.argwhere(stream.left_I_ >= 0).flatten()
        left_P[indices] = naive.distance(
            naive.z_norm(T_full_subseq[indices + n + 1], axis=1),
            naive.z_norm(T_full_subseq[stream.left_I_[indices]], axis=1),
            axis=1,
        )

        npt.assert_allclose(stream.P_, P, atol=1.5e-07)
        npt.assert_allclose(stream.left_P_, left_P, atol=1.5e-07)

        n += 1


def test_stumpi_self_join_KNN():
    m = 3
    zone = int(np.ceil(m / 4))

    for k in range(2, 4):
        with rng.fix_state():
            T = rng.RNG.rand(30)
            stream = stumpi(T, m, egress=False, k=k)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_
            cmp_left_I = stream.left_I_

            ref_mp = naive.stump(stream.T_, m, exclusion_zone=zone, row_wise=True, k=k)
            ref_P = ref_mp[:, :k].astype(np.float64)
            ref_I = ref_mp[:, k : 2 * k].astype(np.int64)
            ref_left_I = ref_mp[:, 2 * k].astype(np.int64)
            ref_left_P = np.full_like(ref_left_I, np.inf, dtype=np.float64)
            for i, j in enumerate(ref_left_I):
                if j >= 0:
                    D = core.mass(stream.T_[i : i + m], stream.T_[j : j + m])
                    ref_left_P[i] = D[0]

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        with rng.fix_state():
            T = rng.RNG.rand(30)
            T = pd.Series(T)
            stream = stumpi(T, m, egress=False, k=k)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_
            cmp_left_I = stream.left_I_

            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_self_join_egress_KNN():
    m = 3

    for k in range(2, 4):
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)

            ref_mp = naive.stumpi_egress(T, m, k=k)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = stumpi(T, m, egress=True, k=k)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            for i in range(34):
                t = rng.RNG.rand()
                ref_mp.update(t)
                stream.update(t)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_.copy()
                cmp_left_I = stream.left_I_

                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
                npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
                npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        with rng.fix_state():
            T = rng.RNG.rand(n)
            T = pd.Series(T)

            ref_mp = naive.stumpi_egress(T, m, k=k)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = stumpi(T, m, egress=True, k=k)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            for i in range(34):
                t = rng.RNG.rand()
                t = rng.RNG.rand()
                ref_mp.update(t)
                stream.update(t)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_.copy()
                cmp_left_I = stream.left_I_

                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
                npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
                npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_self_join_egress_passing_mp():
    m = 3

    with rng.fix_state():
        n = 30
        T = rng.RNG.rand(n)
        mp = naive.stump(T, m)

        ref_mp = naive.stumpi_egress(T, m, mp=mp)
        ref_P = ref_mp.P_.copy()
        ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        ref_left_I = ref_mp.left_I_

        stream = stumpi(T, m, egress=True, mp=mp)

        cmp_P = stream.P_.copy()
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_self_join_with_isconstant():
    m = 3
    zone = int(np.ceil(m / 4))

    with rng.fix_state():
        T = rng.RNG.rand(30)

        quantile_threshold = 0.5
        sliding_stddev = naive.rolling_nanstd(T, m)
        stddev_threshold = np.quantile(sliding_stddev, quantile_threshold)
        isconstant_custom_func = functools.partial(
            naive.isconstant_func_stddev_threshold,
            stddev_threshold=stddev_threshold,
        )

        stream = stumpi(
            T, m, egress=False, T_subseq_isconstant_func=isconstant_custom_func
        )
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_
        cmp_left_I = stream.left_I_

        ref_mp = naive.stump(
            stream.T_,
            m,
            exclusion_zone=zone,
            row_wise=True,
            T_A_subseq_isconstant=isconstant_custom_func,
        )
        ref_P = ref_mp[:, 0].astype(np.float64)
        ref_I = ref_mp[:, 1].astype(np.int64)
        ref_left_I = ref_mp[:, 2].astype(np.int64)
        ref_left_P = np.full(len(ref_P), np.inf, dtype=np.float64)
        for i, j in enumerate(ref_left_I):
            if j >= 0:
                D = core.mass(
                    stream.T_[i : i + m],
                    stream.T_[j : j + m],
                    T_subseq_isconstant=isconstant_custom_func,
                    Q_subseq_isconstant=isconstant_custom_func,
                )
                ref_left_P[i] = D[0]

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        # comparing matrix profile indices are avoided as, in this case,
        # the performant version computes matrix profile in a diagonal
        # manner, which is different than how the naive version computes
        # the full data (i.e. original `T` including egressed points).
        # which is in a `row_wise==True` manner

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        # npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        # with passing `mp`
        T = rng.RNG.rand(30)

        quantile_threshold = 0.5
        sliding_stddev = naive.rolling_nanstd(T, m)
        stddev_threshold = np.quantile(sliding_stddev, quantile_threshold)
        isconstant_custom_func = functools.partial(
            naive.isconstant_func_stddev_threshold,
            stddev_threshold=stddev_threshold,
        )

        mp = naive.stump(
            T, m, row_wise=True, T_A_subseq_isconstant=isconstant_custom_func
        )
        stream = stumpi(
            T, m, egress=False, mp=mp, T_subseq_isconstant_func=isconstant_custom_func
        )
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_
        cmp_left_I = stream.left_I_

        ref_mp = naive.stump(
            stream.T_,
            m,
            exclusion_zone=zone,
            row_wise=True,
            T_A_subseq_isconstant=isconstant_custom_func,
        )
        ref_P = ref_mp[:, 0].astype(np.float64)
        ref_I = ref_mp[:, 1].astype(np.int64)
        ref_left_I = ref_mp[:, 2].astype(np.int64)
        ref_left_P = np.full(len(ref_P), np.inf, dtype=np.float64)
        for i, j in enumerate(ref_left_I):
            if j >= 0:
                D = core.mass(
                    stream.T_[i : i + m],
                    stream.T_[j : j + m],
                    T_subseq_isconstant=isconstant_custom_func,
                    Q_subseq_isconstant=isconstant_custom_func,
                )
                ref_left_P[i] = D[0]

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)


def test_stumpi_self_join_egress_with_isconstant():
    m = 3

    with rng.fix_state():
        n = 30
        T = rng.RNG.rand(n)

        quantile_threshold = 0.5
        sliding_stddev = naive.rolling_nanstd(T, m)
        stddev_threshold = np.quantile(sliding_stddev, quantile_threshold)
        isconstant_custom_func = functools.partial(
            naive.isconstant_func_stddev_threshold,
            stddev_threshold=stddev_threshold,
        )

        ref_mp = naive.stumpi_egress(
            T, m, T_subseq_isconstant_func=isconstant_custom_func
        )
        ref_P = ref_mp.P_.copy()
        ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        ref_left_I = ref_mp.left_I_

        stream = stumpi(
            T, m, egress=True, T_subseq_isconstant_func=isconstant_custom_func
        )

        cmp_P = stream.P_.copy()
        cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

        for i in range(34):
            t = rng.RNG.rand()
            ref_mp.update(t)
            stream.update(t)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            # Comparing the matrix profile indices is allowed as
            # both the naive and the performant versions follow
            # the same approach in updating the matrix profile (indices)
            # arrays.
            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)
