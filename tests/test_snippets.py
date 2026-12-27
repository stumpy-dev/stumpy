import functools

import naive
import numpy as np
import numpy.testing as npt
import pytest

from stumpy import config, rng
from stumpy.snippets import _get_all_profiles, snippets

test_data = [rng.RNG.uniform(-1000, 1000, [64]).astype(np.float64)]
s = [3, 6, 7, 8]
percentage = [0.4, 0.7, 0.8, 0.9]
m = [8, 9, 10]
k = [1, 2, 3]


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
def test_snippets_nan_inf_without_normalization():
    with rng.fix_seed(0):
        T = rng.RNG.normal(size=40)

    T[10] = np.inf
    ref_areas = snippets(T, m=8, k=2, s=4, normalize=False)[4]
    T[10] = np.nan
    cmp_areas = snippets(T, m=8, k=2, s=4, normalize=False)[4]
    npt.assert_allclose(cmp_areas, ref_areas, atol=1.5e-07)


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("k", [0, -1])
def test_snippets_invalid_k(T, k):
    with pytest.raises(ValueError, match="must be greater than or equal to 1"):
        snippets(T, m=8, k=k)


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize(
    "kwargs, ref_s",
    [
        ({"s": 0}, 1),
        ({"s": -1}, 1),
        ({"s": 100}, 8),
        ({"percentage": 0.0}, 1),
        ({"percentage": -0.5}, 1),
    ],
)
def test_snippets_s_clipped(T, kwargs, ref_s):
    ref = snippets(T, m=8, k=2, s=ref_s)
    cmp = snippets(T, m=8, k=2, **kwargs)
    npt.assert_array_equal(cmp[1], ref[1])
    npt.assert_allclose(cmp[2], ref[2])

    ref = snippets(T, m=8, k=2, normalize=False, s=ref_s)
    cmp = snippets(T, m=8, k=2, normalize=False, **kwargs)
    npt.assert_array_equal(cmp[1], ref[1])
    npt.assert_allclose(cmp[2], ref[2])


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
def test_get_all_mpdist_profiles(T, m):
    ref_profiles = naive.get_all_mpdist_profiles(T, m)
    cmp_profiles = _get_all_profiles(T, m)

    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
@pytest.mark.parametrize("percentage", percentage)
def test_get_all_mpdist_profiles_percentage(T, m, percentage):
    ref_profiles = naive.get_all_mpdist_profiles(T, m, percentage=percentage)
    cmp_profiles = _get_all_profiles(T, m, percentage=percentage)

    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
@pytest.mark.parametrize("s", s)
def test_get_all_mpdist_profiles_s(T, m, s):
    ref_profiles = naive.get_all_mpdist_profiles(T, m, s=s)
    cmp_profiles = _get_all_profiles(T, m, s=s)

    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
def test_get_all_mpdist_profiles_with_isconstant(T, m):
    isconstant_custom_func = functools.partial(
        naive.isconstant_func_stddev_threshold, quantile_threshold=0.05
    )
    ref_profiles = naive.get_all_mpdist_profiles(
        T, m, mpdist_T_subseq_isconstant=isconstant_custom_func
    )
    cmp_profiles = _get_all_profiles(
        T, m, mpdist_T_subseq_isconstant=isconstant_custom_func
    )

    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
@pytest.mark.parametrize("k", k)
def test_mpdist_snippets(T, m, k):
    D = _get_all_profiles(
        T,
        m,
    )
    (
        ref_snippets,
        ref_indices,
        ref_profiles,
        ref_fractions,
        ref_areas,
        ref_regimes,
    ) = naive.mpdist_snippets(
        T,
        m,
        k,
        D=D,
    )
    (
        cmp_snippets,
        cmp_indices,
        cmp_profiles,
        cmp_fractions,
        cmp_areas,
        cmp_regimes,
    ) = snippets(T, m, k)

    npt.assert_allclose(
        cmp_snippets, ref_snippets, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_indices, ref_indices, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_fractions, ref_fractions, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_areas, ref_areas, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(cmp_regimes, ref_regimes, atol=1.5e-07)


def test_mpdist_snippets_len_T_multiple_of_m():
    # Regression test: when `len(T) % m == 0`, the final non-overlapping
    # window must be included rather than dropped
    T = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0])

    D = _get_all_profiles(T, m=4)
    npt.assert_equal(D.shape[0], 2)

    _, cmp_indices, *_ = snippets(T, m=4, k=2)
    # Both non-overlapping windows (starting at 0 and 4) must be selected;
    # their ranking order is not asserted
    npt.assert_array_equal(np.sort(cmp_indices), np.array([0, 4]))


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
@pytest.mark.parametrize("k", k)
@pytest.mark.parametrize("percentage", percentage)
def test_mpdist_snippets_percentage(T, m, k, percentage):
    D = _get_all_profiles(
        T,
        m,
        percentage=percentage,
    )
    (
        ref_snippets,
        ref_indices,
        ref_profiles,
        ref_fractions,
        ref_areas,
        ref_regimes,
    ) = naive.mpdist_snippets(
        T,
        m,
        k,
        percentage=percentage,
        D=D,
    )
    (
        cmp_snippets,
        cmp_indices,
        cmp_profiles,
        cmp_fractions,
        cmp_areas,
        cmp_regimes,
    ) = snippets(T, m, k, percentage=percentage)

    npt.assert_allclose(
        cmp_snippets, ref_snippets, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_indices, ref_indices, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_fractions, ref_fractions, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_areas, ref_areas, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(cmp_regimes, ref_regimes, atol=1.5e-07)


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
@pytest.mark.parametrize("k", k)
@pytest.mark.parametrize("s", s)
def test_mpdist_snippets_s(T, m, k, s):
    D = _get_all_profiles(
        T,
        m,
        s=s,
    )
    (
        ref_snippets,
        ref_indices,
        ref_profiles,
        ref_fractions,
        ref_areas,
        ref_regimes,
    ) = naive.mpdist_snippets(
        T,
        m,
        k,
        s=s,
        D=D,
    )
    (
        cmp_snippets,
        cmp_indices,
        cmp_profiles,
        cmp_fractions,
        cmp_areas,
        cmp_regimes,
    ) = snippets(T, m, k, s=s)

    npt.assert_allclose(
        cmp_snippets, ref_snippets, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_indices, ref_indices, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_fractions, ref_fractions, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_areas, ref_areas, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(cmp_regimes, ref_regimes, atol=1.5e-07)


@pytest.mark.parametrize("T", test_data)
@pytest.mark.parametrize("m", m)
@pytest.mark.parametrize("k", k)
@pytest.mark.parametrize("s", s)
def test_mpdist_snippets_s_with_isconstant(T, m, k, s):
    isconstant_custom_func = functools.partial(
        naive.isconstant_func_stddev_threshold, quantile_threshold=0.05
    )
    D = _get_all_profiles(
        T,
        m,
        s=s,
        mpdist_T_subseq_isconstant=isconstant_custom_func,
    )
    (
        ref_snippets,
        ref_indices,
        ref_profiles,
        ref_fractions,
        ref_areas,
        ref_regimes,
    ) = naive.mpdist_snippets(
        T,
        m,
        k,
        s=s,
        mpdist_T_subseq_isconstant=isconstant_custom_func,
        D=D,
    )
    (
        cmp_snippets,
        cmp_indices,
        cmp_profiles,
        cmp_fractions,
        cmp_areas,
        cmp_regimes,
    ) = snippets(T, m, k, s=s, mpdist_T_subseq_isconstant=isconstant_custom_func)

    npt.assert_allclose(
        cmp_snippets, ref_snippets, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_indices, ref_indices, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_profiles, ref_profiles, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_fractions, ref_fractions, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(
        cmp_areas, ref_areas, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
    )
    npt.assert_allclose(cmp_regimes, ref_regimes, atol=1.5e-07)


@pytest.mark.parametrize("substitute", [np.nan, np.inf])
@pytest.mark.parametrize("percentage", [0.5, 1.0])
def test_mpdist_snippets_nan_inf(substitute, percentage):
    # Two alternating patterns with a single non-finite value in the first window
    A = np.array([0.0, 1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 1.0])
    B = np.array([9.0, 2.0, 8.0, 1.0, 9.0, 3.0, 8.0, 0.0])
    T = np.concatenate([A, A, A, B, B, B])
    T[3] = substitute
    m = 8
    k = 2

    ref_D = naive.get_all_mpdist_profiles(T, m, percentage=percentage)
    cmp_D = _get_all_profiles(T, m, percentage=percentage)
    npt.assert_allclose(cmp_D, ref_D, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION)

    ref = naive.mpdist_snippets(T, m, k, percentage=percentage, D=cmp_D)
    cmp = snippets(T, m, k, percentage=percentage)
    for ref_arr, cmp_arr in zip(ref, cmp):
        npt.assert_allclose(
            cmp_arr, ref_arr, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
        )

    _, cmp_indices, _, cmp_fractions, cmp_areas, _ = cmp
    # One finite window from each pattern must be selected
    npt.assert_array_equal(np.sort(cmp_indices // (3 * m)), [0, 1])
    assert 0 not in cmp_indices
    assert np.all(np.isfinite(cmp_areas))

    npt.assert_allclose(np.sum(cmp_fractions), 1.0)


@pytest.mark.parametrize("substitute", [np.nan, np.inf])
def test_mpdist_snippets_nan_inf_k_exceeds_usable_windows(substitute):
    # Only the second of the three non-overlapping windows is usable
    m = 8
    k = 2
    T = test_data[0][: 3 * m].copy()
    T[[3, 19]] = substitute

    D = _get_all_profiles(T, m)
    ref = naive.mpdist_snippets(T, m, k, D=D)
    cmp = snippets(T, m, k)
    for ref_arr, cmp_arr in zip(ref, cmp):
        npt.assert_allclose(
            cmp_arr, ref_arr, atol=1.5 * 10**-config.STUMPY_TEST_PRECISION
        )

    cmp_snippets, cmp_indices, _, cmp_fractions, _, _ = cmp
    # The usable window is repeated instead of selecting an unusable window
    npt.assert_array_equal(cmp_indices, [m, m])
    assert np.all(np.isfinite(cmp_snippets))
    npt.assert_allclose(cmp_fractions, [1.0, 0.0])


@pytest.mark.parametrize("substitute", [np.nan, np.inf])
def test_mpdist_snippets_nan_inf_no_usable_windows(substitute):
    m = 8
    T = test_data[0].copy()
    T[3::m] = substitute

    with pytest.raises(ValueError, match="windows in `T` are unusable"):
        naive.mpdist_snippets(T, m, k=2, D=_get_all_profiles(T, m))

    with pytest.raises(ValueError, match="windows in `T` are unusable"):
        snippets(T, m, k=2)
