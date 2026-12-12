import numpy as np
import pytest

from PyFixedReps import TileCoder, Tiling, full, pairs, singletons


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
