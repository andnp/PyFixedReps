import numpy as np
import pytest

from PyFixedReps import TileCoder, TileCoderConfig


@pytest.mark.parametrize('dims', [2, 8])
@pytest.mark.parametrize('tilings', [8, 32])
def test_benchmark_encode(benchmark, dims: int, tilings: int):
    tc = TileCoder(TileCoderConfig(dims=dims, tilings=tilings, tiles=8))
    x = np.full(dims, 0.37)

    benchmark.group = f'tc-encode-d{dims}-t{tilings}'
    benchmark(tc.encode, x)


@pytest.mark.parametrize('dims', [2, 8])
@pytest.mark.parametrize('tilings', [8, 32])
def test_benchmark_get_indices(benchmark, dims: int, tilings: int):
    tc = TileCoder(TileCoderConfig(dims=dims, tilings=tilings, tiles=8))
    x = np.full(dims, 0.37)

    benchmark.group = f'tc-get-indices-d{dims}-t{tilings}'
    benchmark(tc.get_indices, x)
