import functools

import mersenne
import naive
import numpy as np
import numpy.testing as npt
import pytest
import tornado.ioloop
from dask.distributed import Client, LocalCluster

from stumpy import core, rng
from stumpy.ostinato import ostinato, ostinatoed


@pytest.fixture(scope="module")
def dask_cluster():
    cluster = LocalCluster(
        n_workers=2,
        threads_per_worker=2,
        dashboard_address=None,
        worker_dashboard_address=None,
    )
    yield cluster.scheduler_address
    try:
        cluster.close(timeout=60)
    except tornado.ioloop.TimeoutError:  # pragma: no cover
        pass


@pytest.mark.parametrize("runs", range(25))
def test_random_ostinato(runs):
    m = 50
    Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]

    ref_radius, ref_Ts_idx, ref_subseq_idx = naive.ostinato(Ts, m)
    cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinato(Ts, m)

    npt.assert_allclose(cmp_radius, ref_radius, atol=1.5e-07)
    npt.assert_allclose(cmp_Ts_idx, ref_Ts_idx, atol=1.5e-07)
    npt.assert_allclose(cmp_subseq_idx, ref_subseq_idx, atol=1.5e-07)


@pytest.mark.parametrize("seed", [79, 109, 112, 133, 151, 161, 251, 275, 309, 355])
def test_deterministic_ostinato(seed):
    m = 50
    state = mersenne.seed_to_state(seed)
    with rng.fix_state(state):
        Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]

        ref_radius, ref_Ts_idx, ref_subseq_idx = naive.ostinato(Ts, m)
        cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinato(Ts, m)

        npt.assert_allclose(cmp_radius, ref_radius, atol=1.5e-07)
        npt.assert_allclose(cmp_Ts_idx, ref_Ts_idx, atol=1.5e-07)
        npt.assert_allclose(cmp_subseq_idx, ref_subseq_idx, atol=1.5e-07)


@pytest.mark.parametrize("runs", range(25))
def test_random_ostinatoed(runs, dask_cluster):
    with Client(dask_cluster) as dask_client:
        m = 50
        Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]

        ref_radius, ref_Ts_idx, ref_subseq_idx = naive.ostinato(Ts, m)
        cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinatoed(dask_client, Ts, m)

        npt.assert_allclose(cmp_radius, ref_radius, atol=1.5e-07)
        npt.assert_allclose(cmp_Ts_idx, ref_Ts_idx, atol=1.5e-07)
        npt.assert_allclose(cmp_subseq_idx, ref_subseq_idx, atol=1.5e-07)


@pytest.mark.parametrize("seed", [79, 109, 112, 133, 151, 161, 251, 275, 309, 355])
def test_deterministic_ostinatoed(seed, dask_cluster):
    with Client(dask_cluster) as dask_client:
        m = 50
        state = mersenne.seed_to_state(seed)
        with rng.fix_state(state):
            Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]

            ref_radius, ref_Ts_idx, ref_subseq_idx = naive.ostinato(Ts, m)
            cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinatoed(dask_client, Ts, m)

            npt.assert_allclose(cmp_radius, ref_radius, atol=1.5e-07)
            npt.assert_allclose(cmp_Ts_idx, ref_Ts_idx, atol=1.5e-07)
            npt.assert_allclose(cmp_subseq_idx, ref_subseq_idx, atol=1.5e-07)


@pytest.mark.parametrize("runs", range(25))
def test_random_ostinato_with_isconstant(runs):
    isconstant_custom_func = functools.partial(
        naive.isconstant_func_stddev_threshold, quantile_threshold=0.05
    )

    m = 50
    Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]
    Ts_subseq_isconstant = [isconstant_custom_func for _ in range(len(Ts))]

    ref_radius, ref_Ts_idx, ref_subseq_idx = naive.ostinato(
        Ts, m, Ts_subseq_isconstant=Ts_subseq_isconstant
    )
    cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinato(
        Ts, m, Ts_subseq_isconstant=Ts_subseq_isconstant
    )

    npt.assert_allclose(cmp_radius, ref_radius, atol=1.5e-07)
    npt.assert_allclose(cmp_Ts_idx, ref_Ts_idx, atol=1.5e-07)
    npt.assert_allclose(cmp_subseq_idx, ref_subseq_idx, atol=1.5e-07)


@pytest.mark.parametrize("seed", [79, 109, 112, 133, 151, 161, 251, 275, 309, 355])
def test_deterministic_ostinatoed_with_isconstant(seed, dask_cluster):
    isconstant_custom_func = functools.partial(
        naive.isconstant_func_stddev_threshold, quantile_threshold=0.05
    )

    with Client(dask_cluster) as dask_client:
        m = 50
        state = mersenne.seed_to_state(seed)
        with rng.fix_state(state):
            Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]

            l = 64 - m + 1
            subseq_isconsant = np.full(l, 0, dtype=bool)
            subseq_isconsant[rng.RNG.randint(0, l)] = True
            Ts_subseq_isconstant = [
                subseq_isconsant,
                None,
                isconstant_custom_func,
            ]

            ref_radius, ref_Ts_idx, ref_subseq_idx = naive.ostinato(
                Ts, m, Ts_subseq_isconstant=Ts_subseq_isconstant
            )
            cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinatoed(
                dask_client, Ts, m, Ts_subseq_isconstant=Ts_subseq_isconstant
            )

            npt.assert_allclose(cmp_radius, ref_radius, atol=1.5e-07)
            npt.assert_allclose(cmp_Ts_idx, ref_Ts_idx, atol=1.5e-07)
            npt.assert_allclose(cmp_subseq_idx, ref_subseq_idx, atol=1.5e-07)


def test_input_not_overwritten_ostinato():
    # ostinato preprocesses its input, a list of time series,
    # by replacing nan value with 0 in each time series.
    # This test ensures that the original input is not overwritten
    m = 50
    Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]
    for T in Ts:
        T[0] = np.nan

    # raise error if ostinato overwrite its input
    Ts_input = [T.copy() for T in Ts]
    ostinato(Ts_input, m)
    for i in range(len(Ts)):
        ref_T = Ts[i]
        cmp_T = Ts_input[i]
        npt.assert_allclose(
            cmp_T[np.isfinite(cmp_T)], ref_T[np.isfinite(ref_T)], atol=1.5e-07
        )


def test_isconstant_not_overwritten_ostinato():
    # This test ensures that the `Ts_subseq_isconstant` list that is passed to
    # `ostinato` is not overwritten
    m = 8
    Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]
    isconstant_custom_func = functools.partial(
        naive.isconstant_func_stddev_threshold, quantile_threshold=0.05
    )
    ref_Ts_subseq_isconstant = [None, isconstant_custom_func, isconstant_custom_func]
    cmp_Ts_subseq_isconstant = ref_Ts_subseq_isconstant.copy()

    # This test should fail if `ostinato` modifies the input list
    # `cmp_Ts_subseq_isconstant` in place
    ostinato(Ts, m, Ts_subseq_isconstant=cmp_Ts_subseq_isconstant)

    for ref, cmp in zip(ref_Ts_subseq_isconstant, cmp_Ts_subseq_isconstant):
        assert cmp is ref


def test_isconstant_arrays_not_overwritten_ostinato():
    # This test ensures that the boolean arrays in the `Ts_subseq_isconstant` list
    # that is passed to `ostinato` are not overwritten when `Ts` contains np.nan
    m = 8
    Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]
    Ts[0][20] = np.nan

    Ts_subseq_isconstant = [np.zeros(len(T) - m + 1, dtype=bool) for T in Ts]
    Ts_subseq_isconstant[0][20] = True

    # Although `Ts_subseq_isconstant[0][20]` is `True`, `ostinato` treats it as
    # `False` internally since it corresponds to a non-finite subsequence. This
    # check ensures that `ostinato` does NOT modify the input array in place.
    ostinato(Ts, m, Ts_subseq_isconstant=Ts_subseq_isconstant)
    assert Ts_subseq_isconstant[0][20]


def test_extract_several_consensus_ostinato():
    # This test is to further ensure that the function `ostinato`
    # does not tamper with the original data.
    Ts = [rng.RNG.rand(n) for n in [256, 512, 1024]]
    ref_Ts = [T.copy() for T in Ts]
    cmp_Ts = [T.copy() for T in Ts]

    m = 20

    k = 5  # Get the first `k` consensus motifs
    for _ in range(k):
        # Find consensus motif and its NN in each time series in cmp_Ts
        # Remove them from cmp_Ts as well as ref_Ts, and assert that the
        # two time series are the same
        radius, Ts_idx, subseq_idx = ostinato(cmp_Ts, m)
        consensus_motif = cmp_Ts[Ts_idx][subseq_idx : subseq_idx + m].copy()
        for i in range(len(cmp_Ts)):
            if i == Ts_idx:
                query_idx = subseq_idx
            else:
                query_idx = None

            idx = np.argmin(core.mass(consensus_motif, cmp_Ts[i], query_idx=query_idx))
            cmp_Ts[i][idx : idx + m] = np.nan
            ref_Ts[i][idx : idx + m] = np.nan

            npt.assert_allclose(
                cmp_Ts[i][np.isfinite(cmp_Ts[i])],
                ref_Ts[i][np.isfinite(ref_Ts[i])],
                atol=1.5e-07,
            )


def test_input_not_overwritten_ostinatoed(dask_cluster):
    # ostinatoed preprocesses its input, a list of time series,
    # by replacing nan value with 0 in each time series.
    # This test ensures that the original input is not overwritten
    with Client(dask_cluster) as dask_client:
        m = 50
        Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]
        for T in Ts:
            T[0] = np.nan

        # raise error if ostinato overwrite its input
        Ts_input = [T.copy() for T in Ts]
        ostinatoed(dask_client, Ts_input, m)
        for i in range(len(Ts)):
            ref_T = Ts[i]
            cmp_T = Ts_input[i]
            npt.assert_allclose(
                cmp_T[np.isfinite(cmp_T)], ref_T[np.isfinite(ref_T)], atol=1.5e-07
            )


def test_isconstant_not_overwritten_ostinatoed(dask_cluster):
    # This test ensures that the `Ts_subseq_isconstant` list that is passed to
    # `ostinatoed` is not overwritten
    with Client(dask_cluster) as dask_client:
        m = 8
        Ts = [rng.RNG.rand(n) for n in [64, 128, 256]]
        isconstant_custom_func = functools.partial(
            naive.isconstant_func_stddev_threshold, quantile_threshold=0.05
        )
        ref_Ts_subseq_isconstant = [
            None,
            isconstant_custom_func,
            isconstant_custom_func,
        ]
        cmp_Ts_subseq_isconstant = ref_Ts_subseq_isconstant.copy()

        # This test should fail if `ostinatoed` modifies the input list
        # `cmp_Ts_subseq_isconstant` in place
        ostinatoed(dask_client, Ts, m, Ts_subseq_isconstant=cmp_Ts_subseq_isconstant)

        for ref, cmp in zip(ref_Ts_subseq_isconstant, cmp_Ts_subseq_isconstant):
            assert cmp is ref


def test_extract_several_consensus_ostinatoed(dask_cluster):
    # This test is to further ensure that the function `ostinatoed`
    # does not tamper with the original data.
    Ts = [rng.RNG.rand(n) for n in [256, 512, 1024]]
    ref_Ts = [T.copy() for T in Ts]
    cmp_Ts = [T.copy() for T in Ts]

    m = 20

    with Client(dask_cluster) as dask_client:
        k = 5  # Get the first `k` consensus motifs
        for _ in range(k):
            # Find consensus motif and its NN in each time series in cmp_Ts
            # Remove them from cmp_Ts as well as ref_Ts, and assert that the
            # two time series are the same
            radius, Ts_idx, subseq_idx = ostinatoed(dask_client, cmp_Ts, m)
            consensus_motif = cmp_Ts[Ts_idx][subseq_idx : subseq_idx + m].copy()
            for i in range(len(cmp_Ts)):
                if i == Ts_idx:
                    query_idx = subseq_idx
                else:
                    query_idx = None

                idx = np.argmin(
                    core.mass(consensus_motif, cmp_Ts[i], query_idx=query_idx)
                )
                cmp_Ts[i][idx : idx + m] = np.nan
                ref_Ts[i][idx : idx + m] = np.nan

                npt.assert_allclose(
                    cmp_Ts[i][np.isfinite(cmp_Ts[i])],
                    ref_Ts[i][np.isfinite(ref_Ts[i])],
                    atol=1.5e-07,
                )


def test_ostinato_nan_inf():
    Ts = [
        np.array([np.nan, 1.0, 2.0, 100.0, -50.0, 300.0]),
        np.array([0.0, 1.0, 2.0, -200.0, 400.0, -100.0]),
        np.array([0.0, 1.0, 2.0, 500.0, -300.0, 200.0]),
    ]
    m = 3

    cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinato(Ts, m)
    npt.assert_allclose(cmp_radius, 0.5842289781065817, atol=1.5e-07)
    assert cmp_Ts_idx == 2
    assert cmp_subseq_idx == 1


def test_ostinatoed_nan_inf(dask_cluster):
    with Client(dask_cluster) as dask_client:
        Ts = [
            np.array([np.nan, 1.0, 2.0, 100.0, -50.0, 300.0]),
            np.array([0.0, 1.0, 2.0, -200.0, 400.0, -100.0]),
            np.array([0.0, 1.0, 2.0, 500.0, -300.0, 200.0]),
        ]
        m = 3

        cmp_radius, cmp_Ts_idx, cmp_subseq_idx = ostinatoed(dask_client, Ts, m)
        npt.assert_allclose(cmp_radius, 0.5842289781065817)
        assert cmp_Ts_idx == 2
        assert cmp_subseq_idx == 1
