import pickle

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from PyFixedReps import TileCoder, Tiling
from PyFixedReps.TileCoder import Bound, Offset

OFFSETS: list[Offset] = ['asymmetric', 'cascade', 'even', 'random']
BOUNDS: list[Bound] = ['clip', 'wrap']

SETTINGS = settings(max_examples=200, deadline=None)

# Dyadic grid so that x and x + 1 are exact in floating point.
UNIT_GRID = st.integers(-48, 160).map(lambda k: k / 64)


@st.composite
def group_of(draw: st.DrawFn, dims: int) -> Tiling:
    count = draw(st.integers(1, dims))
    axes = draw(st.permutations(range(dims)))[:count]

    return Tiling(
        dims=list(axes),
        tiles=draw(st.integers(1, 8)),
        tilings=draw(st.integers(1, 8)),
        offset=draw(st.sampled_from(OFFSETS)),
        bound=draw(st.sampled_from(BOUNDS)),
        hash_size=draw(st.none() | st.integers(1, 50)),
    )


@st.composite
def coder_configs(draw: st.DrawFn) -> tuple[int, list[Tiling], int, list[list[float]]]:
    dims = draw(st.integers(1, 4))
    groups = draw(st.lists(group_of(dims), min_size=1, max_size=3))
    seed = draw(st.integers(0, 2**31 - 1))
    states = draw(st.lists(st.lists(UNIT_GRID, min_size=dims, max_size=dims), min_size=1, max_size=5))

    return dims, groups, seed, states


@st.composite
def exact_single_group(draw: st.DrawFn, wrap_only: bool) -> tuple[int, Tiling, int]:
    dims = draw(st.integers(1, 4))
    bound: Bound = 'wrap' if wrap_only else 'clip'
    group = Tiling(
        dims=range(dims),
        tiles=draw(st.integers(1, 8)),
        tilings=1 if not wrap_only else draw(st.integers(1, 8)),
        offset=draw(st.sampled_from(OFFSETS)),
        bound=bound,
    )
    seed = draw(st.integers(0, 2**31 - 1))

    return dims, group, seed


class TestEncodingInvariants:
    @SETTINGS
    @given(coder_configs())
    def test_each_tiling_contributes_one_index_inside_its_group_block(self, config):
        """Each group's indices are exactly one per tiling and lie inside that group's own block of the index space."""
        dims, groups, seed, states = config
        tc = TileCoder(dims, groups, seed=seed)
        sizes = [TileCoder(dims, [g]).features() for g in groups]

        for x in states:
            indices = tc.encode(x)
            assert indices.shape == (tc.active(),)

            start = 0
            base = 0
            for group, size in zip(groups, sizes):
                block = indices[start:start + group.tilings]
                assert np.all((block >= base) & (block < base + size))
                start += group.tilings
                base += size

    @SETTINGS
    @given(coder_configs())
    def test_every_index_is_below_features(self, config):
        """No index escapes the feature space reported by features()."""
        dims, groups, seed, states = config
        tc = TileCoder(dims, groups, seed=seed)

        for x in states:
            indices = tc.encode(x)
            assert np.all((indices >= 0) & (indices < tc.features()))

    @SETTINGS
    @given(coder_configs())
    def test_encoding_is_deterministic(self, config):
        """Encoding the same state twice with one coder gives identical indices."""
        dims, groups, seed, states = config
        tc = TileCoder(dims, groups, seed=seed)

        for x in states:
            assert np.array_equal(tc.encode(x), tc.encode(x))

    @SETTINGS
    @given(coder_configs())
    def test_pickle_round_trip_preserves_encoding(self, config):
        """A pickled and restored coder reports the same sizes and encodes every state identically."""
        dims, groups, seed, states = config
        tc = TileCoder(dims, groups, seed=seed)
        restored = pickle.loads(pickle.dumps(tc))

        assert restored.features() == tc.features()
        for x in states:
            assert np.array_equal(restored.encode(x), tc.encode(x))

    @SETTINGS
    @given(coder_configs())
    def test_batch_encoding_equals_stacked_single_states(self, config):
        """Encoding a batch returns the same rows as encoding each state on its own."""
        dims, groups, seed, states = config
        tc = TileCoder(dims, groups, seed=seed)

        batch = tc.encode(states)

        assert np.array_equal(batch, np.stack([tc.encode(x) for x in states]))


class TestAxisMonotonicity:
    @SETTINGS
    @given(
        exact_single_group(wrap_only=False),
        st.data(),
    )
    def test_clip_never_moves_an_axis_cell_down_when_its_input_rises(self, case, data):
        """With one exact clip tiling, raising one coordinate never lowers that axis's cell."""
        dims, group, seed = case
        tc = TileCoder(dims, [group], seed=seed)
        x = data.draw(st.lists(UNIT_GRID, min_size=dims, max_size=dims))
        axis = data.draw(st.integers(0, dims - 1))
        delta = data.draw(UNIT_GRID.filter(lambda v: v >= 0))
        raised = list(x)
        raised[axis] = x[axis] + delta

        low = int(tc.encode(x)[0])
        high = int(tc.encode(raised)[0])

        tiles = group.tiles
        assert isinstance(tiles, int)
        assert (high // tiles**axis) % tiles >= (low // tiles**axis) % tiles


class TestPeriodicity:
    @SETTINGS
    @given(exact_single_group(wrap_only=True), st.data())
    def test_wrap_gives_the_same_indices_one_span_apart(self, case, data):
        """With exact wrap-only groups, a state and the same state shifted by the input span encode identically."""
        dims, group, seed = case
        tc = TileCoder(dims, [group], seed=seed)
        x = data.draw(st.lists(UNIT_GRID, min_size=dims, max_size=dims))
        shifted = [v + 1.0 for v in x]

        assert np.array_equal(tc.encode(x), tc.encode(shifted))
