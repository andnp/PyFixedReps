import numpy as np
import pytest

from PyFixedReps import (
    Fourier,
    Polynomial,
    RandomFourier,
    TileCoder,
    Tiling,
    full,
    pairs,
    singletons,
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
