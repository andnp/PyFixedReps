import numpy as np
import pytest

from PyFixedReps import TileCoder, Tiling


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
