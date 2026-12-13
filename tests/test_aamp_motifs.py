import mersenne
import naive
import numpy as np
import numpy.testing as npt
import pytest

from stumpy import core, rng, stump
from stumpy.aamp_motifs import aamp_match, aamp_motifs

test_data = [
    (
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, 0.0, -0.5]),
    ),
    (
        np.array([0.0, 1.0, 2.0]),
        np.array([0.1, 1.0, 2.0, 3.0, -1.0, 0.1, 1.0, 2.0, -0.5]),
    ),
    (rng.RNG.uniform(-1000, 1000, [8]), rng.RNG.uniform(-1000, 1000, [64])),
]


def naive_aamp_match(Q, T, p, excl_zone, max_distance):
    m = Q.shape[0]
    D = naive.aamp_distance_profile(Q, T, m, p)

    # Finds all indices that have a lower distance profile value `D`
    # than `atol + rtol * D`
    matches = []
    for i in range(D.size):
        dist = D[i]
        if dist <= max_distance:
            matches.append(i)

    # Removes indices that are inside the exclusion zone of some occurrence with
    # a smaller distance to the query
    matches.sort(key=lambda x: D[x])
    result = []
    while len(matches) > 0:
        o = matches[0]
        result.append([D[o], o])
        matches = [x for x in matches if x < o - excl_zone or x > o + excl_zone]

    return np.array(result, dtype=object)


def naive_aamp_motifs(T, m, max_motifs, max_matches, p=2.0):
    # To avoid complexity, this naive function is written
    # such that each array in the output has shape
    # (max_motif, max_matches).

    # To this end, the following items are considered:
    # 1. `max_distance` and `cutoff` are both hardcoded and
    # set to np.inf
    # 2. If the number of subsequence, i.e. `len(T)-m+1`, is
    # not less than `m * max_motifs * max_matches`, then the
    # output definitely has the shape (max_motif, max_matches).

    l = len(T) - m + 1
    excl_zone = int(np.ceil(m / 4))

    output_shape = (max_motifs, max_matches)
    motif_distances = np.full(output_shape, -np.inf, dtype=np.float64)
    motif_indices = np.full(output_shape, -1, dtype=np.int64)

    D = naive.aamp_distance_matrix(T, T, m, p)
    D[np.isnan(D)] = np.inf
    for i in range(D.shape[0]):
        naive.apply_exclusion_zone(D[i], i, excl_zone, np.inf)

    P = np.min(D, axis=1)
    for i in range(max_motifs):
        distances = []
        indices = []

        idx = np.argmin(P)

        # self match
        distances.append(0)
        indices.append(idx)
        naive.apply_exclusion_zone(P, idx, excl_zone, np.inf)

        # Explore distance profile D[idx] till `max_matches` are found.
        naive.apply_exclusion_zone(D[idx], idx, excl_zone, np.inf)
        for _ in range(l):
            if len(distances) >= max_matches:
                break

            nn = np.argmin(D[idx])
            distances.append(D[idx, nn])
            indices.append(nn)

            # Update D[idx] to avoid finding matches that are trivial to
            # each other.
            naive.apply_exclusion_zone(D[idx], nn, excl_zone, np.inf)

            # Update P after the discovery of each match so that the
            # match cannot be selected as the motif next time.
            naive.apply_exclusion_zone(P, nn, excl_zone, np.inf)

            # Note that a discovered match cannot be selected as motif but
            # it can still be selected again as a match for another motif.

        motif_distances[i] = distances
        motif_indices[i] = indices

    return motif_distances, motif_indices


def test_aamp_motifs_one_motif():
    # The top motif for m=3 is a [0 1 0] at indices 0 and 5, while the occurrence
    # at index 9 is not a motif in the aamp case.
    T = np.array([0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, 0.0, -0.5, 2.0, 3.0, 2.0])
    m = 3
    max_motifs = 1

    ref_indices = [[0, 5]]
    ref_profile_values = [[0.0, 0.0]]

    for p in [1.0, 2.0, 3.0]:
        mp = naive.aamp(T, m, p=p)
        cmp_distance_values, cmp_indices = aamp_motifs(
            T,
            mp[:, 0],
            max_motifs=max_motifs,
            max_distance=0.001,
            cutoff=np.inf,
            p=p,
        )

        npt.assert_array_equal(cmp_indices, ref_indices)
        npt.assert_allclose(cmp_distance_values, ref_profile_values, atol=1.5e-04)


def test_aamp_motifs_two_motifs():
    # Fix seed and state, because in some case motifs can be off by an index resulting
    # in test fails, which is caused since one of the motifs is not repeated perfectly
    # in T.
    state = mersenne.seed_to_state(1234)
    with rng.fix_state(state):
        # The time series is random noise with two motifs for m=10:
        # * (almost) identical step functions at indices 10, 110 and 210
        # * identical linear slopes at indices 70 and 170
        T = rng.RNG.normal(size=300)
        m = 20

        T[10:30] = 1
        T[12:28] = 2

        # This is not part of the motif in the aamp case
        T[110:130] = 3
        T[112:128] = 6
        T[120] = 6.6

        T[210:230] = 1
        T[212:228] = 2
        T[220] = 1.9
        # naive.distance(naive.z_norm(T[10:30]), naive.z_norm(T[110:130])) = 0.47
        # naive.distance(naive.z_norm(T[10:30]), naive.z_norm(T[210:230])) = 0.24
        # naive.distance(naive.z_norm(T[110:130]), naive.z_norm(T[210:230])) = 0.72
        # Hence T[10:30] is the motif representative for this motif

        T[70:90] = np.arange(m) * 0.1
        T[170:190] = np.arange(m) * 0.1
        # naive.distance(naive.z_norm(T[70:90]), naive.z_norm(T[170:190])) = 0.0

        max_motifs = 2

        mp = naive.aamp(T, m)

        # ref_indices = [[70, 170], [10, 210]]
        ref_profile_values = [
            [0.0, 0.0],
            [
                0.0,
                naive.distance(T[10:30], T[210:230]),
            ],
        ]

        cmp_distance_values, cmp_indices = aamp_motifs(
            T,
            mp[:, 0],
            max_motifs=max_motifs,
            max_distance=0.5,
            cutoff=np.inf,
        )

        # We ignore indices because of sorting ambiguities for equal distances.
        # As long as the distances are correct, the indices will be too.
        npt.assert_allclose(cmp_distance_values, ref_profile_values, atol=1.5e-06)


def test_aamp_motifs():
    T = rng.RNG.rand(64)
    m = 3

    max_motifs = 3
    max_matches = 4
    max_distance = np.inf
    cutoff = np.inf

    for p in [1.0, 2.0, 3.0]:
        # naive
        # `max_distance` and `cutoff` are hard-coded, and set to np.inf.
        ref_distances, ref_indices = naive_aamp_motifs(
            T, m, max_motifs, max_matches, p=p
        )

        # performant
        mp = naive.aamp(T, m, p=p, row_wise=True)
        cmp_distance, cmp_indices = aamp_motifs(
            T,
            mp[:, 0].astype(np.float64),
            min_neighbors=1,
            max_distance=max_distance,
            cutoff=cutoff,
            max_matches=max_matches,
            max_motifs=max_motifs,
            p=p,
        )

        npt.assert_allclose(cmp_indices, ref_indices, atol=1.5e-07)
        npt.assert_allclose(cmp_distance, ref_distances, atol=1.5e-07)


def test_aamp_naive_match_exact():
    # The query can be found as a perfect match two times in the time series
    T = np.array([0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, 0.0, -0.5])
    Q = np.array([0.0, 1.0, 0.0])
    m = Q.shape[0]
    excl_zone = int(np.ceil(m / 4))

    for p in [1.0, 2.0, 3.0]:
        ref = [[0, 0], [0, 5]]
        cmp = list(
            naive_aamp_match(
                Q,
                T,
                p=p,
                excl_zone=excl_zone,
                max_distance=0.001,  # Small max_distance as matches are identical
            )
        )
        # To avoid sorting errors we first sort based on distance and then based on
        # indices
        cmp.sort(key=lambda x: (x[1], x[0]))

        npt.assert_allclose(
            np.array(cmp).astype(np.float64),
            np.array(ref).astype(np.float64),
            atol=1.5e-07,
        )


def test_aamp_naive_match_exclusion_zone():
    # The query appears as a perfect match at location 1 and as very close matches
    # (z-normalized distance of 0.05) at location 0 and 7 (at index 11, the query is
    # not matched in the aamp case).
    # However, since we apply an exclusion zone, the match at index 0 is ignored
    T = np.array(
        [0.1, 1.0, 2.0, 0.0, 1.0, 2.0, -1.0, 0.1, 1.0, 2.0, -0.5, 0.2, 2.0, 4.0]
    )
    Q = np.array([0.0, 1.0, 2.0])
    m = Q.shape[0]
    # Extra large exclusion zone to exclude the first almost perfect match
    excl_zone = m

    for p in [1.0, 2.0, 3.0]:
        ref = [
            [0, 3],
            [naive.distance(Q, T[7 : 7 + m], p=p), 7],
        ]
        cmp = list(
            naive_aamp_match(
                Q,
                T,
                p=p,
                excl_zone=excl_zone,
                max_distance=0.2,
            )
        )
        # To avoid sorting errors we first sort based on distance and then based on
        # indices
        cmp.sort(key=lambda x: (x[0], x[1]))

        npt.assert_allclose(
            np.array(cmp).astype(np.float64),
            np.array(ref).astype(np.float64),
            atol=1.5e-07,
        )


@pytest.mark.parametrize("Q, T", test_data)
def test_aamp_match(Q, T):
    m = Q.shape[0]
    excl_zone = int(np.ceil(m / 4))
    max_distance = 0.3

    for p in [1.0, 2.0, 3.0]:
        ref = naive_aamp_match(
            Q,
            T,
            p=p,
            excl_zone=excl_zone,
            max_distance=max_distance,
        )

        cmp = aamp_match(
            Q,
            T,
            p=p,
            max_matches=None,
            max_distance=max_distance,
        )

        npt.assert_allclose(
            cmp.astype(np.float64), ref.astype(np.float64), atol=1.5e-07
        )


@pytest.mark.parametrize("Q, T", test_data)
def test_aamp_match_T_subseq_isfinite(Q, T):
    m = Q.shape[0]
    excl_zone = int(np.ceil(m / 4))
    max_distance = 0.3
    T, T_subseq_isfinite = core.preprocess_non_normalized(T, len(Q))

    for p in [1.0, 2.0, 3.0]:
        ref = naive_aamp_match(
            Q,
            T,
            p=p,
            excl_zone=excl_zone,
            max_distance=max_distance,
        )

        cmp = aamp_match(
            Q,
            T,
            T_subseq_isfinite,
            p=p,
            max_matches=None,
            max_distance=max_distance,
        )

        npt.assert_allclose(
            cmp.astype(np.float64), ref.astype(np.float64), atol=1.5e-07
        )


def test_aamp_match_query_idx():
    T = rng.RNG.uniform(-1000, 1000, [64])
    m = 8
    query_idx = 20
    Q = T[query_idx : query_idx + m]

    # `mass_absolute` zeroes the self-match distance when told where `Q` lives.
    D = core.mass_absolute(Q, T, query_idx=query_idx)
    npt.assert_allclose(D[query_idx], 0.0, atol=1.5e-07)

    # A `Q` that is not the subsequence at `query_idx` must still return the
    # self-match first, and must warn, exactly as `stumpy.match` does.
    with pytest.warns(UserWarning):
        out = aamp_match(Q + 0.5, T, query_idx=query_idx, max_distance=1.0)

    assert out[0, 1] == query_idx
    npt.assert_allclose(out[0, 0], 0.0, atol=1.5e-07)


@pytest.mark.parametrize("max_distance", [1, np.int64(1), np.float32(1.0)])
def test_aamp_match_max_distance_numeric_types(max_distance):
    T = rng.RNG.rand(64)
    Q = T[10:20]

    ref = aamp_match(Q, T, max_matches=None, max_distance=1.0)
    cmp = aamp_match(Q, T, max_matches=None, max_distance=max_distance)

    npt.assert_allclose(cmp.astype(np.float64), ref.astype(np.float64), atol=1.5e-07)


@pytest.mark.parametrize("max_distance", [1, np.int64(1), np.float32(1.0)])
def test_aamp_motifs_max_distance_numeric_types(max_distance):
    T = rng.RNG.rand(64)
    m = 3
    mp = naive.aamp(T, m)
    P = mp[:, 0].astype(np.float64)

    ref_distances, ref_indices = aamp_motifs(
        T, P, max_distance=1.0, cutoff=np.inf, max_motifs=3
    )
    cmp_distances, cmp_indices = aamp_motifs(
        T, P, max_distance=max_distance, cutoff=np.inf, max_motifs=3
    )

    npt.assert_allclose(cmp_indices, ref_indices, atol=1.5e-07)
    npt.assert_allclose(cmp_distances, ref_distances, atol=1.5e-07)


def test_aamp_motifs_excludes_nonfinite_match():
    T = np.array([0.0, 1.0, 2.0, 10.0, 0.0, 1.0, 2.0, 10.0, np.nan, 1.0, 2.0])
    m = 3
    P = stump(T, m, normalize=False)[:, 0]
    _, indices = aamp_motifs(T, P, max_distance=0.0, cutoff=np.inf)
    npt.assert_array_equal(indices, [[0, 4]])
