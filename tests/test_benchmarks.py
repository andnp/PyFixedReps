import itertools

import numpy as np
import pytest

from PyFixedReps import (
    IFDD,
    AdaptiveTileCoder,
    Fourier,
    Kanerva,
    Polynomial,
    ProtoValueFunctions,
    RandomFourier,
    SparseTraces,
    TileCoder,
    Tiling,
    full,
    pairs,
    singletons,
    sparse_add,
    sparse_dot,
)
from PyFixedReps.RBF import RBF


@pytest.mark.parametrize('dims', [2, 8])
@pytest.mark.parametrize('tilings', [8, 32])
def test_benchmark_encode(benchmark, dims: int, tilings: int):
    tc = TileCoder(dims, [Tiling(dims=range(dims), tiles=8, tilings=tilings)])
    x = np.full(dims, 0.37)

    benchmark.group = f'tc-encode-d{dims}-t{tilings}'
    benchmark(tc.encode, x)


@pytest.mark.parametrize('dims', [2, 8])
@pytest.mark.parametrize('tilings', [8, 32])
def test_benchmark_encode_dense(benchmark, dims: int, tilings: int):
    tc = TileCoder(dims, [Tiling(dims=range(dims), tiles=8, tilings=tilings)])
    x = np.full(dims, 0.37)

    benchmark.group = f'tc-encode-dense-d{dims}-t{tilings}'
    benchmark(tc.encode_dense, x)


@pytest.mark.parametrize('n', [1024, 100_000])
def test_benchmark_encode_batch(benchmark, n: int):
    tc = TileCoder(8, full(range(8), 8, 32))
    states = np.random.default_rng(0).random((n, 8))

    benchmark.group = f'tc-encode-batch-n{n}-d8-t32'
    benchmark(tc.encode, states)


def test_benchmark_encode_singletons(benchmark):
    tc = TileCoder(8, singletons(range(8), 8, 8))
    x = np.full(8, 0.37)

    benchmark.group = 'tc-encode-singletons-d8-t8'
    benchmark(tc.encode, x)


def test_benchmark_encode_pairs(benchmark):
    tc = TileCoder(6, pairs(range(6), 8, 8))
    x = np.full(6, 0.37)

    benchmark.group = 'tc-encode-pairs-d6-t8'
    benchmark(tc.encode, x)


def test_benchmark_encode_hashed_full(benchmark):
    tc = TileCoder(16, [Tiling(dims=range(16), tiles=8, tilings=8, hash_size=2**16)])
    x = np.full(16, 0.37)

    benchmark.group = 'tc-encode-hashed-full-d16-t8'
    benchmark(tc.encode, x)


def test_benchmark_rbf_encode(benchmark):
    rbf = RBF(np.random.default_rng(0).random((256, 4)), width=0.5)
    x = np.full(4, 0.37)

    benchmark.group = 'rbf-encode-k256-d4'
    benchmark(rbf.encode, x)


def test_benchmark_rbf_encode_batch(benchmark):
    rbf = RBF(np.random.default_rng(0).random((256, 4)), width=0.5)
    states = np.random.default_rng(1).random((10_000, 4))

    benchmark.group = 'rbf-encode-batch-n10000-k256-d4'
    benchmark(rbf.encode, states)


def test_benchmark_rbf_encode_sparse(benchmark):
    rbf = RBF(np.random.default_rng(0).random((256, 4)), width=0.5, k_nearest=8)
    x = np.full(4, 0.37)

    benchmark.group = 'rbf-sparse-k8-k256-d4'
    benchmark(rbf.encode_sparse, x)


@pytest.mark.parametrize('prototypes', [1024, 8192])
def test_benchmark_kanerva_encode(benchmark, prototypes: int):
    kanerva = Kanerva(8, prototypes, k_nearest=16, seed=0)
    x = np.full(8, 0.37)

    benchmark.group = f'kanerva-encode-p{prototypes}-k16-d8'
    benchmark(kanerva.encode, x)


@pytest.mark.parametrize('prototypes', [1024, 8192])
def test_benchmark_kanerva_encode_batch(benchmark, prototypes: int):
    kanerva = Kanerva(8, prototypes, k_nearest=16, seed=0)
    states = np.random.default_rng(1).random((10_000, 8))

    benchmark.group = f'kanerva-encode-batch-n10000-p{prototypes}-k16-d8'
    benchmark(kanerva.encode, states)


def test_benchmark_proto_value_fit(benchmark):
    samples = np.random.default_rng(0).random((1000, 2))

    benchmark.group = 'pvf-fit-m1000-d2-k10-f20'
    benchmark.pedantic(
        ProtoValueFunctions.fit,
        args=(samples,),
        kwargs={'features': 20, 'neighbors': 10},
        rounds=3,
        iterations=1,
    )


def test_benchmark_proto_value_encode(benchmark):
    samples = np.random.default_rng(0).random((1000, 2))
    pvf = ProtoValueFunctions.fit(samples, features=20, neighbors=10)
    x = np.full(2, 0.37)

    benchmark.group = 'pvf-encode-m1000-d2-k10-f20'
    benchmark(pvf.encode, x)


def test_benchmark_proto_value_encode_batch(benchmark):
    samples = np.random.default_rng(0).random((1000, 2))
    pvf = ProtoValueFunctions.fit(samples, features=20, neighbors=10)
    states = np.random.default_rng(1).random((10_000, 2))

    benchmark.group = 'pvf-encode-batch-n10000-m1000-d2-k10-f20'
    benchmark(pvf.encode, states)


def test_benchmark_fourier_encode(benchmark):
    fourier = Fourier(4, 4)
    x = np.full(4, 0.37)

    benchmark.group = 'fourier-encode-o4-d4'
    benchmark(fourier.encode, x)


def test_benchmark_fourier_encode_batch(benchmark):
    fourier = Fourier(4, 4)
    states = np.random.default_rng(0).random((10_000, 4))

    benchmark.group = 'fourier-encode-batch-n10000-o4-d4'
    benchmark(fourier.encode, states)


def test_benchmark_polynomial_encode(benchmark):
    polynomial = Polynomial(4, 4)
    x = np.full(4, 0.37)

    benchmark.group = 'polynomial-encode-o4-d4'
    benchmark(polynomial.encode, x)


def test_benchmark_polynomial_encode_batch(benchmark):
    polynomial = Polynomial(4, 4)
    states = np.random.default_rng(0).random((10_000, 4))

    benchmark.group = 'polynomial-encode-batch-n10000-o4-d4'
    benchmark(polynomial.encode, states)


def test_benchmark_random_fourier_encode(benchmark):
    rf = RandomFourier(4, 256, width=0.5, seed=0)
    x = np.full(4, 0.37)

    benchmark.group = 'random-fourier-encode-f256-d4'
    benchmark(rf.encode, x)


def test_benchmark_random_fourier_encode_batch(benchmark):
    rf = RandomFourier(4, 256, width=0.5, seed=0)
    states = np.random.default_rng(0).random((10_000, 4))

    benchmark.group = 'random-fourier-encode-batch-n10000-f256-d4'
    benchmark(rf.encode, states)


SPARSE_FEATURES = 2**20
SPARSE_ACTIVE = 32
SPARSE_BATCH = 1024


def _sparse_weights() -> np.ndarray:
    return np.random.default_rng(0).normal(size=SPARSE_FEATURES)


def _sparse_indices(shape: int | tuple[int, int]) -> np.ndarray:
    return np.random.default_rng(1).integers(0, SPARSE_FEATURES, size=shape)


def test_benchmark_sparse_dot(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices(SPARSE_ACTIVE)

    benchmark.group = 'sparse-dot-k32-f2^20'
    benchmark(sparse_dot, w, idx)


def test_benchmark_sparse_dot_numpy(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices(SPARSE_ACTIVE)

    benchmark.group = 'sparse-dot-k32-f2^20'
    benchmark(lambda: w[idx].sum())


def test_benchmark_sparse_add(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices(SPARSE_ACTIVE)

    benchmark.group = 'sparse-add-k32-f2^20'
    benchmark(sparse_add, w, idx, 0.5)


def test_benchmark_sparse_add_numpy(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices(SPARSE_ACTIVE)

    benchmark.group = 'sparse-add-k32-f2^20'
    benchmark(np.add.at, w, idx, 0.5)


def test_benchmark_sparse_dot_batch(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices((SPARSE_BATCH, SPARSE_ACTIVE))

    benchmark.group = 'sparse-dot-batch-n1024-k32-f2^20'
    benchmark(sparse_dot, w, idx)


def test_benchmark_sparse_dot_batch_numpy(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices((SPARSE_BATCH, SPARSE_ACTIVE))

    benchmark.group = 'sparse-dot-batch-n1024-k32-f2^20'
    benchmark(lambda: w[idx].sum(axis=1))


def test_benchmark_sparse_add_batch(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices((SPARSE_BATCH, SPARSE_ACTIVE))
    deltas = np.random.default_rng(2).normal(size=SPARSE_BATCH)

    benchmark.group = 'sparse-add-batch-n1024-k32-f2^20'
    benchmark(sparse_add, w, idx, deltas)


def test_benchmark_sparse_add_batch_numpy(benchmark):
    w = _sparse_weights()
    idx = _sparse_indices((SPARSE_BATCH, SPARSE_ACTIVE))
    deltas = np.random.default_rng(2).normal(size=SPARSE_BATCH)

    benchmark.group = 'sparse-add-batch-n1024-k32-f2^20'
    benchmark(np.add.at, w, idx, deltas[:, None])


def _live_trace_batches() -> list[np.ndarray]:
    rng = np.random.default_rng(3)
    pool = rng.choice(SPARSE_FEATURES, size=500, replace=False)
    return [pool[rng.choice(500, size=SPARSE_ACTIVE, replace=False)] for _ in range(64)]


def test_benchmark_sparse_traces_cycle(benchmark):
    batches = itertools.cycle(_live_trace_batches())
    traces = SparseTraces(SPARSE_FEATURES)
    w = _sparse_weights()

    def cycle():
        traces.decay(0.9)
        traces.add(next(batches))
        traces.apply(w, 0.1)

    benchmark.group = 'traces-cycle-live500-f2^20'
    benchmark(cycle)


def test_benchmark_dense_traces_cycle(benchmark):
    batches = itertools.cycle(_live_trace_batches())
    dense = np.zeros(SPARSE_FEATURES)
    w = _sparse_weights()

    def cycle():
        np.multiply(dense, 0.9, out=dense)
        np.add.at(dense, next(batches), 1.0)
        np.add(w, 0.1 * dense, out=w)

    benchmark.group = 'traces-cycle-live500-f2^20'
    benchmark(cycle)


def grown_adaptive_coder(tiles: int) -> AdaptiveTileCoder:
    coder = AdaptiveTileCoder(2, input_ranges=[(0, 1), (0, 1)], patience=50, max_tiles=tiles)
    rng = np.random.default_rng(0)
    while coder.features() < tiles:
        x = rng.random(2)
        coder.update(x, float(x[0] + x[1] > 1.0), 0.1)
    return coder


def test_benchmark_adaptive_update(benchmark):
    coder = grown_adaptive_coder(256)
    x = np.full(2, 0.37)

    benchmark.group = 'atc-update-d2-tiles256'
    benchmark(coder.update, x, 0.5, 0.1)


def test_benchmark_adaptive_value(benchmark):
    coder = grown_adaptive_coder(256)
    x = np.full(2, 0.37)

    benchmark.group = 'atc-value-d2-tiles256'
    benchmark(coder.value, x)


def test_benchmark_adaptive_value_batch(benchmark):
    coder = grown_adaptive_coder(256)
    states = np.random.default_rng(1).random((10_000, 2))

    benchmark.group = 'atc-value-batch-n10000-d2-tiles256'
    benchmark(coder.value, states)


def grown_ifdd(conjunctions: int) -> IFDD:
    ifdd = IFDD(TileCoder(8, singletons(range(8), tiles=8, tilings=4)), threshold=0.0)
    base = ifdd.features()
    rng = np.random.default_rng(0)
    while ifdd.features() - base < conjunctions:
        ifdd.discover(rng.random(8), 1.0)
    return ifdd


@pytest.mark.parametrize('conjunctions', [0, 500])
def test_benchmark_ifdd_encode(benchmark, conjunctions: int):
    ifdd = grown_ifdd(conjunctions)
    x = np.random.default_rng(1).random(8)

    benchmark.group = f'ifdd-encode-d8-t4-c{conjunctions}'
    benchmark(ifdd.encode, x)


@pytest.mark.parametrize('conjunctions', [0, 500])
def test_benchmark_ifdd_discover(benchmark, conjunctions: int):
    ifdd = grown_ifdd(conjunctions)
    x = np.random.default_rng(1).random(8)

    benchmark.group = f'ifdd-discover-d8-t4-c{conjunctions}'
    benchmark(ifdd.discover, x, 0.0)
