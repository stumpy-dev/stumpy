import naive
import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from stumpy import config, core, rng
from stumpy.aampi import aampi

substitution_locations = [(slice(0, 0), 0, -1, slice(1, 3), [0, 3])]
substitution_values = [np.nan, np.inf]


def test_aampi_int_input():
    with pytest.raises(TypeError):
        aampi(np.arange(10), 5)


def test_aampi_self_join():
    m = 3

    for p in [1.0, 2.0, 3.0]:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)
            stream = aampi(T, m, egress=False, p=p)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_
            cmp_left_I = stream.left_I_

            ref_mp = naive.aamp(stream.T_, m, p=p)
            ref_P = ref_mp[:, 0]
            ref_I = ref_mp[:, 1]
            ref_left_P = np.full(ref_P.shape, np.inf)
            ref_left_I = ref_mp[:, 2]
            for i, j in enumerate(ref_left_I):
                if j >= 0:
                    ref_left_P[i] = np.linalg.norm(
                        stream.T_[i : i + m] - stream.T_[j : j + m], ord=p
                    )

            naive.replace_inf(ref_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(
                cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_left_P.astype(np.float64),
                ref_left_P.astype(np.float64),
                atol=1.5e-07,
            )
            npt.assert_allclose(
                cmp_left_I.astype(np.float64),
                ref_left_I.astype(np.float64),
                atol=1.5e-07,
            )

        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)
            T = pd.Series(T)
            stream = aampi(T, m, egress=False, p=p)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_
            cmp_left_I = stream.left_I_

            naive.replace_inf(cmp_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(
                cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_left_P.astype(np.float64),
                ref_left_P.astype(np.float64),
                atol=1.5e-07,
            )
            npt.assert_allclose(
                cmp_left_I.astype(np.float64),
                ref_left_I.astype(np.float64),
                atol=1.5e-07,
            )


def test_aampi_self_join_egress():
    m = 3

    for p in [1.0, 2.0, 3.0]:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)

            ref_mp = naive.aampi_egress(T, m, p=p)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = aampi(T, m, egress=True, p=p)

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

            ref_mp = naive.aampi_egress(T, m, p=p)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_

            stream = aampi(T, m, egress=True, p=p)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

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
def test_aampi_init_nan_inf_self_join(substitute, substitution_locations):
    m = 3

    for substitution_location in substitution_locations:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)

            if substitution_location == -1:
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute
            stream = aampi(T, m, egress=False)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            stream.T_[substitution_location] = substitute
            ref_mp = naive.aamp(stream.T_, m)
            ref_P = ref_mp[:, 0]
            ref_I = ref_mp[:, 1]

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)
            npt.assert_allclose(
                cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
            )

        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)

            if substitution_location == -1:  # pragma: no cover
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute
            T = pd.Series(T)
            stream = aampi(T, m, egress=False)
            for i in range(34):
                t = rng.RNG.rand()
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            naive.replace_inf(cmp_P)

            npt.assert_allclose(
                cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
            )


@pytest.mark.parametrize("substitute", substitution_values)
@pytest.mark.parametrize("substitution_locations", substitution_locations)
def test_aampi_init_nan_inf_self_join_egress(substitute, substitution_locations):
    m = 3

    for substitution_location in substitution_locations:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)

            if substitution_location == -1:
                substitution_location = T.shape[0] - 1
            T[substitution_location] = substitute

            ref_mp = naive.aampi_egress(T, m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = aampi(T, m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(ref_left_P)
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
            n = 30
            T = rng.RNG.rand(n)
            T = pd.Series(T)

            ref_mp = naive.aampi_egress(T, m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = aampi(T, m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_left_P)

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
def test_aampi_stream_nan_inf_self_join(substitute, substitution_locations):
    m = 3

    for substitution_location in substitution_locations:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(64)

            stream = aampi(T[:n], m, egress=False)
            if substitution_location == -1:
                substitution_location = T[n:].shape[0] - 1
            T[n:][substitution_location] = substitute
            for t in T[n:]:
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            stream.T_[n:][substitution_location] = substitute
            ref_mp = naive.aamp(stream.T_, m)
            ref_P = ref_mp[:, 0]
            ref_I = ref_mp[:, 1]

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)

            npt.assert_allclose(
                cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
            )

        with rng.fix_state():
            T = rng.RNG.rand(64)

            stream = aampi(pd.Series(T[:n]), m, egress=False)
            if substitution_location == -1:  # pragma: no cover
                substitution_location = T[n:].shape[0] - 1
            T[n:][substitution_location] = substitute
            for t in T[n:]:
                stream.update(t)

            cmp_P = stream.P_
            cmp_I = stream.I_

            naive.replace_inf(cmp_P)

            npt.assert_allclose(
                cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
            )
            npt.assert_allclose(
                cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
            )


@pytest.mark.parametrize("substitute", substitution_values)
@pytest.mark.parametrize("substitution_locations", substitution_locations)
def test_aampi_stream_nan_inf_self_join_egress(substitute, substitution_locations):
    m = 3

    for substitution_location in substitution_locations:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(64)

            ref_mp = naive.aampi_egress(T[:n], m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = aampi(T[:n], m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(ref_left_P)
            naive.replace_inf(cmp_left_P)

            npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
            npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)
            npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)
            npt.assert_allclose(cmp_left_I, ref_left_I, atol=1.5e-07)

            if substitution_location == -1:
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

        with rng.fix_state():
            T = rng.RNG.rand(64)

            ref_mp = naive.aampi_egress(T[:n], m)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = aampi(pd.Series(T[:n]), m, egress=True)

            cmp_P = stream.P_.copy()
            cmp_I = stream.I_
            cmp_left_P = stream.left_P_.copy()
            cmp_left_I = stream.left_I_

            naive.replace_inf(ref_P)
            naive.replace_inf(cmp_P)
            naive.replace_inf(ref_left_P)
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


def test_aampi_constant_subsequence_self_join():
    m = 3

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )
        stream = aampi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        ref_mp = naive.aamp(stream.T_, m)
        ref_P = ref_mp[:, 0]
        # ref_I = ref_mp[:, 1]

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)

        npt.assert_allclose(
            cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
        )
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )
        T = pd.Series(T)
        stream = aampi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        naive.replace_inf(cmp_P)

        npt.assert_allclose(
            cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
        )
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)


def test_aampi_constant_subsequence_self_join_egress():
    m = 3

    with rng.fix_state():
        T = np.concatenate(
            (np.zeros(20, dtype=np.float64), np.ones(10, dtype=np.float64))
        )

        ref_mp = naive.aampi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = aampi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(ref_left_P)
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

        ref_mp = naive.aampi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = aampi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(ref_left_P)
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


def test_aampi_update_constant_subsequence_self_join():
    m = 3

    T_full = rng.RNG.rand(64)  # generate random data
    T_full[40:55] = 3  # add constant level interval

    T_stream = T_full[:10].copy()
    stream = aampi(T_stream, m, egress=False)

    for i in range(len(T_stream), len(T_full)):
        t = T_full[i]
        stream.update(t)

    cmp_P = stream.P_

    ref_mp = naive.aamp(stream.T_, m)
    ref_P = ref_mp[:, 0]

    naive.replace_inf(ref_P)
    naive.replace_inf(cmp_P)
    npt.assert_allclose(
        cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
    )

    T_full = pd.Series(T_full)
    T_stream = T_full[:10].copy()
    stream = aampi(T_stream, m, egress=False)

    for i in range(len(T_stream), len(T_full)):
        t = T_full[i]
        stream.update(t)

    cmp_P = stream.P_

    naive.replace_inf(cmp_P)
    npt.assert_allclose(
        cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
    )


def test_aampi_update_constant_subsequence_self_join_egress():
    m = 3

    T_full = rng.RNG.rand(64)  # generate random data
    T_full[40:55] = 3  # add constant level interval
    T_stream = T_full[:10].copy()

    ref_mp = naive.aampi_egress(T_stream, m)
    ref_P = ref_mp.P_.copy()
    ref_left_P = ref_mp.left_P_.copy()

    stream = aampi(T_stream, m, egress=True)

    for i in range(len(T_stream), len(T_full)):
        t = T_full[i]
        ref_mp.update(t)
        stream.update(t)

        cmp_P = stream.P_.copy()
        cmp_left_P = stream.left_P_.copy()

        ref_P = ref_mp.P_.copy()
        ref_left_P = ref_mp.left_P_.copy()

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)

    T_full = pd.Series(T_full)
    T_stream = T_full[:10].copy()

    ref_mp = naive.aampi_egress(T_stream, m)
    ref_P = ref_mp.P_.copy()
    ref_left_P = ref_mp.left_P_.copy()

    stream = aampi(T_stream, m, egress=True)

    for i in range(len(T_stream), len(T_full)):
        t = T_full[i]
        ref_mp.update(t)
        stream.update(t)

        cmp_P = stream.P_.copy()
        cmp_left_P = stream.left_P_.copy()

        ref_P = ref_mp.P_.copy()
        ref_left_P = ref_mp.left_P_.copy()

        naive.replace_inf(ref_P)
        naive.replace_inf(ref_left_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(cmp_left_P)

        npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
        npt.assert_allclose(cmp_left_P, ref_left_P, atol=1.5e-07)


def test_aampi_identical_subsequence_self_join():
    m = 3
    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical
        stream = aampi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        ref_mp = naive.aamp(stream.T_, m)
        ref_P = ref_mp[:, 0]
        # ref_I = ref_mp[:, 1]

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)

        npt.assert_allclose(
            cmp_P.astype(np.float64),
            ref_P.astype(np.float64),
            atol=1.5 * 10**-config.STUMPY_TEST_PRECISION,
        )
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical
        T = pd.Series(T)
        stream = aampi(T, m, egress=False)
        for i in range(34):
            t = rng.RNG.rand()
            stream.update(t)

        cmp_P = stream.P_
        # cmp_I = stream.I_

        naive.replace_inf(cmp_P)

        npt.assert_allclose(
            cmp_P.astype(np.float64),
            ref_P.astype(np.float64),
            atol=1.5 * 10**-config.STUMPY_TEST_PRECISION,
        )
        # npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)


def test_aampi_identical_subsequence_self_join_egress():
    m = 3

    with rng.fix_state():
        identical = rng.RNG.rand(8)
        T = rng.RNG.rand(20)
        T[1 : 1 + identical.shape[0]] = identical
        T[11 : 11 + identical.shape[0]] = identical

        ref_mp = naive.aampi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = aampi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(ref_left_P)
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

        ref_mp = naive.aampi_egress(T, m)
        ref_P = ref_mp.P_.copy()
        # ref_I = ref_mp.I_
        ref_left_P = ref_mp.left_P_.copy()
        # ref_left_I = ref_mp.left_I_

        stream = aampi(T, m, egress=True)

        cmp_P = stream.P_.copy()
        # cmp_I = stream.I_
        cmp_left_P = stream.left_P_.copy()
        # cmp_left_I = stream.left_I_

        naive.replace_inf(ref_P)
        naive.replace_inf(cmp_P)
        naive.replace_inf(ref_left_P)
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


def test_aampi_profile_index_match():
    T_full = rng.RNG.rand(64)
    m = 3
    T_full_subseq = core.rolling_window(T_full, m)
    warm_start = 8

    T_stream = T_full[:warm_start].copy()
    stream = aampi(T_stream, m, egress=True)
    ref_P = np.full(stream.P_.shape, np.inf)
    ref_left_P = np.full(stream.left_P_.shape, np.inf)

    n = 0
    for i in range(len(T_stream), len(T_full)):
        t = T_full[i]
        stream.update(t)

        ref_P[:] = np.inf
        idx = np.argwhere(stream.I_ >= 0).flatten()
        ref_P[idx] = naive.distance(
            T_full_subseq[idx + n + 1], T_full_subseq[stream.I_[idx]], axis=1
        )

        ref_left_P[:] = np.inf
        idx = np.argwhere(stream.left_I_ >= 0).flatten()
        ref_left_P[idx] = naive.distance(
            T_full_subseq[idx + n + 1], T_full_subseq[stream.left_I_[idx]], axis=1
        )

        npt.assert_allclose(stream.P_, ref_P, atol=1.5e-07)
        npt.assert_allclose(stream.left_P_, ref_left_P, atol=1.5e-07)

        n += 1


def test_aampi_self_join_KNN():
    m = 3
    for k in range(2, 4):
        for p in [1.0, 2.0, 3.0]:
            with rng.fix_state():
                n = 30
                T = rng.RNG.rand(n)
                stream = aampi(T, m, egress=False, p=p, k=k)
                for i in range(34):
                    t = rng.RNG.rand()
                    stream.update(t)

                cmp_P = stream.P_
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_
                cmp_left_I = stream.left_I_

                ref_mp = naive.aamp(stream.T_, m, p=p, k=k)
                ref_P = ref_mp[:, :k]
                ref_I = ref_mp[:, k : 2 * k]

                ref_left_I = ref_mp[:, 2 * k]
                ref_left_P = np.full_like(ref_left_I, np.inf, dtype=np.float64)
                for i, j in enumerate(ref_left_I):
                    if j >= 0:
                        ref_left_P[i] = np.linalg.norm(
                            stream.T_[i : i + m] - stream.T_[j : j + m], ord=p
                        )

                naive.replace_inf(ref_P)
                naive.replace_inf(ref_left_P)
                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(
                    cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
                )
                npt.assert_allclose(
                    cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
                )
                npt.assert_allclose(
                    cmp_left_P.astype(np.float64),
                    ref_left_P.astype(np.float64),
                    atol=1.5e-07,
                )
                npt.assert_allclose(
                    cmp_left_I.astype(np.float64),
                    ref_left_I.astype(np.float64),
                    atol=1.5e-07,
                )

            with rng.fix_state():
                n = 30
                T = rng.RNG.rand(n)
                T = pd.Series(T)
                stream = aampi(T, m, egress=False, p=p, k=k)
                for i in range(34):
                    t = rng.RNG.rand()
                    stream.update(t)

                cmp_P = stream.P_
                cmp_I = stream.I_
                cmp_left_P = stream.left_P_
                cmp_left_I = stream.left_I_

                naive.replace_inf(cmp_P)
                naive.replace_inf(cmp_left_P)

                npt.assert_allclose(
                    cmp_P.astype(np.float64), ref_P.astype(np.float64), atol=1.5e-07
                )
                npt.assert_allclose(
                    cmp_I.astype(np.float64), ref_I.astype(np.float64), atol=1.5e-07
                )
                npt.assert_allclose(
                    cmp_left_P.astype(np.float64),
                    ref_left_P.astype(np.float64),
                    atol=1.5e-07,
                )
                npt.assert_allclose(
                    cmp_left_I.astype(np.float64),
                    ref_left_I.astype(np.float64),
                    atol=1.5e-07,
                )


def test_aampi_self_join_egress_KNN():
    m = 3
    for k in range(2, 4):
        for p in [1.0, 2.0, 3.0]:
            with rng.fix_state():
                n = 30
                T = rng.RNG.rand(n)

                ref_mp = naive.aampi_egress(T, m, p=p, k=k)
                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_
                ref_left_P = ref_mp.left_P_.copy()
                ref_left_I = ref_mp.left_I_

                stream = aampi(T, m, egress=True, p=p, k=k)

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

                ref_mp = naive.aampi_egress(T, m, p=p, k=k)
                ref_P = ref_mp.P_.copy()
                ref_I = ref_mp.I_

                stream = aampi(T, m, egress=True, p=p, k=k)

                cmp_P = stream.P_.copy()
                cmp_I = stream.I_

                naive.replace_inf(ref_P)
                naive.replace_inf(cmp_P)

                npt.assert_allclose(cmp_P, ref_P, atol=1.5e-07)
                npt.assert_allclose(cmp_I, ref_I, atol=1.5e-07)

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


def test_aampi_reuses_precomputed_left_distance():
    T = np.array([1.0, 2.0, 4.0, 3.0, 1.0, 5.0])
    m = 3
    mp = naive.aamp(T, m)

    # The last window's nearest neighbor is to its left. Round its distance
    # so we can tell whether the stream copied it or calculated it again.
    mp[-1, 0] = round(mp[-1, 0], 3)

    stream = aampi(T, m, mp=mp)
    assert stream.left_P_[-1] == mp[-1, 0]


def test_aampi_self_join_egress_passing_mp():
    m = 3

    for p in [1.0, 2.0, 3.0]:
        with rng.fix_state():
            n = 30
            T = rng.RNG.rand(n)
            mp = naive.aamp(T, m, p=p)

            ref_mp = naive.aampi_egress(T, m, p=p, mp=mp)
            ref_P = ref_mp.P_.copy()
            ref_I = ref_mp.I_
            ref_left_P = ref_mp.left_P_.copy()
            ref_left_I = ref_mp.left_I_

            stream = aampi(T, m, egress=True, p=p, mp=mp)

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
