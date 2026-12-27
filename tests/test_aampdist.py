import naive
import numpy as np
import numpy.testing as npt
import pytest
import tornado.ioloop
from dask.distributed import Client, LocalCluster

from stumpy import rng
from stumpy.aampdist import _aampdist_vect, aampdist, aampdisted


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


test_data = [
    (
        np.array([9, 8100, -60, 7], dtype=np.float64),
        np.array([584, -11, 23, 79, 1001, 0, -19], dtype=np.float64),
    ),
    (
        rng.RNG.uniform(-1000, 1000, size=8).astype(np.float64),
        rng.RNG.uniform(-1000, 1000, size=64).astype(np.float64),
    ),
]

percentage = [0.25, 0.5, 0.75]
k = [0, 1, 2, 3, 4]


@pytest.mark.parametrize("T_A, T_B", test_data)
def test_aampdist_vect(T_A, T_B):
    m = 3
    for p in [1.0, 2.0, 3.0]:
        ref_aampdist_vect = naive.aampdist_vect(T_A, T_B, m, p=p)
        cmp_aampdist_vect = _aampdist_vect(T_A, T_B, m, p=p)

        npt.assert_allclose(cmp_aampdist_vect, ref_aampdist_vect, atol=1.5e-07)


def test_aampdist_vect_nan_T_B():
    m = 3
    percentage = 0.5
    T_A = rng.RNG.uniform(-1000, 1000, size=8)
    T_B = rng.RNG.uniform(-1000, 1000, size=64)
    T_B[[10, 30, 50]] = np.nan
    for p in [1.0, 2.0, 3.0]:
        ref_aampdist_vect = naive.aampdist_vect(T_A, T_B, m, percentage=percentage, p=p)
        cmp_aampdist_vect = _aampdist_vect(T_A, T_B, m, percentage=percentage, p=p)

        npt.assert_allclose(cmp_aampdist_vect, ref_aampdist_vect, atol=1.5e-07)


@pytest.mark.parametrize("T_A, T_B", test_data)
@pytest.mark.parametrize("percentage", percentage)
def test_aampdist_vect_percentage(T_A, T_B, percentage):
    m = 3
    ref_aampdist_vect = naive.aampdist_vect(T_A, T_B, m, percentage=percentage)
    cmp_aampdist_vect = _aampdist_vect(T_A, T_B, m, percentage=percentage)

    npt.assert_allclose(cmp_aampdist_vect, ref_aampdist_vect, atol=1.5e-07)


@pytest.mark.parametrize("T_A, T_B", test_data)
@pytest.mark.parametrize("k", k)
def test_aampdist_vect_k(T_A, T_B, k):
    m = 3
    ref_aampdist_vect = naive.aampdist_vect(T_A, T_B, m, k=k)
    cmp_aampdist_vect = _aampdist_vect(T_A, T_B, m, k=k)

    npt.assert_allclose(cmp_aampdist_vect, ref_aampdist_vect, atol=1.5e-07)


@pytest.mark.parametrize("T_A, T_B", test_data)
def test_aampdist(T_A, T_B):
    m = 3
    for p in [1.0, 2.0, 3.0]:
        ref_mpdist = naive.aampdist(T_A, T_B, m, p=p)
        cmp_mpdist = aampdist(T_A, T_B, m, p=p)

        npt.assert_allclose(cmp_mpdist, ref_mpdist, atol=1.5e-07)


@pytest.mark.parametrize("T_A, T_B", test_data)
@pytest.mark.parametrize("percentage", percentage)
def test_aampdist_percentage(T_A, T_B, percentage):
    m = 3
    ref_mpdist = naive.aampdist(T_A, T_B, m, percentage=percentage)
    cmp_mpdist = aampdist(T_A, T_B, m, percentage=percentage)

    npt.assert_allclose(cmp_mpdist, ref_mpdist, atol=1.5e-07)


@pytest.mark.parametrize("T_A, T_B", test_data)
@pytest.mark.parametrize("k", k)
def test_aampdist_k(T_A, T_B, k):
    m = 3
    ref_mpdist = naive.aampdist(T_A, T_B, m, k=k)
    cmp_mpdist = aampdist(T_A, T_B, m, k=k)

    npt.assert_allclose(cmp_mpdist, ref_mpdist, atol=1.5e-07)


@pytest.mark.filterwarnings("ignore:numpy.dtype size changed")
@pytest.mark.filterwarnings("ignore:numpy.ufunc size changed")
@pytest.mark.filterwarnings("ignore:numpy.ndarray size changed")
@pytest.mark.filterwarnings("ignore:\\s+Port 8787 is already in use:UserWarning")
@pytest.mark.parametrize("T_A, T_B", test_data)
def test_aampdisted(T_A, T_B, dask_cluster):
    with Client(dask_cluster) as dask_client:
        m = 3
        for p in [1.0, 2.0, 3.0]:
            ref_mpdist = naive.aampdist(T_A, T_B, m, p=p)
            cmp_mpdist = aampdisted(dask_client, T_A, T_B, m, p=p)

            npt.assert_allclose(cmp_mpdist, ref_mpdist, atol=1.5e-07)
