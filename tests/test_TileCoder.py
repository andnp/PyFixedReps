import pickle
from typing import cast

import numpy as np
import pytest

from PyFixedReps import TileCoder, Tiling, full, pairs, singletons
from PyFixedReps._rust import TileCoderCore
from PyFixedReps.TileCoder import Bound, Offset

# Hand-computed expectations use the roadmap offset formulas in unit space.


class TestLayout:
    def test_one_dim_cells_follow_tile_width(self):
        """A single 1-D tiling with two tiles splits the unit interval at 0.5 and clips the upper edge."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=2)])

        assert tc.features() == 2
        assert tc.active() == 1
        assert list(tc.encode([0.0])) == [0]
        assert list(tc.encode([0.4])) == [0]
        assert list(tc.encode([0.5])) == [1]
        assert list(tc.encode([1.0])) == [1]

    def test_two_dims_first_dim_varies_fastest(self):
        """Cells of a 2-D group are mixed-radix indexed with the first dim as the least significant digit."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)])

        assert tc.features() == 4
        assert list(tc.encode([0.0, 0.0])) == [0]
        assert list(tc.encode([0.99, 0.0])) == [1]
        assert list(tc.encode([0.0, 0.99])) == [2]
        assert list(tc.encode([0.6, 0.8])) == [3]

    def test_features_count_tilings_times_cells(self):
        """features() is tilings times the product of tiles, and active() is one index per tiling."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=3, tilings=4)])

        assert tc.features() == 4 * 3 * 3
        assert tc.active() == 4


class TestOffsets:
    # Two dims with tiles=2 (width 0.5), tilings=4, input (0.3, 0.3).
    # Each tiling has 4 cells, so tiling i starts at index 4 * i.

    def test_asymmetric_offsets_differ_per_dim(self):
        """Asymmetric offsets shift dim j by (i * (2j + 1)) mod n, so the two dims move differently."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2, tilings=4, offset='asymmetric')])

        assert list(tc.encode([0.3, 0.3])) == [0, 6, 11, 13]

    def test_cascade_offsets_shift_all_dims_equally(self):
        """Cascade offsets shift every dim of tiling i by i * width / n."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2, tilings=4, offset='cascade')])

        assert list(tc.encode([0.3, 0.3])) == [0, 4, 11, 15]

    def test_even_offsets_center_the_tilings_around_zero(self):
        """Even offsets shift tiling i by (i - n / 2) * width / n, so half the tilings move down."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2, tilings=4, offset='even')])

        assert list(tc.encode([0.3, 0.3])) == [0, 4, 8, 12]

    def test_asymmetric_is_the_default_offset(self):
        """Omitting offset gives the same encoding as requesting asymmetric explicitly."""
        default = TileCoder(2, [Tiling(dims=[0, 1], tiles=3, tilings=4)])
        explicit = TileCoder(2, [Tiling(dims=[0, 1], tiles=3, tilings=4, offset='asymmetric')])

        for x in ([0.1, 0.9], [0.5, 0.5], [0.77, 0.2]):
            assert list(default.encode(x)) == list(explicit.encode(x))

    def test_random_offsets_reproduce_with_the_same_seed(self):
        """Random offsets drawn from the same seed give identical encodings over a grid of states."""
        grid = [[x, y] for x in np.linspace(0, 1, 7) for y in np.linspace(0, 1, 7)]
        a = TileCoder(2, [Tiling(dims=[0, 1], tiles=4, tilings=3, offset='random')], seed=7)
        b = TileCoder(2, [Tiling(dims=[0, 1], tiles=4, tilings=3, offset='random')], seed=7)

        for x in grid:
            assert list(a.encode(x)) == list(b.encode(x))

    def test_random_offsets_change_with_the_seed(self):
        """A different seed moves at least one state into a different cell."""
        grid = [[x, y] for x in np.linspace(0, 1, 7) for y in np.linspace(0, 1, 7)]
        a = TileCoder(2, [Tiling(dims=[0, 1], tiles=4, tilings=3, offset='random')], seed=7)
        b = TileCoder(2, [Tiling(dims=[0, 1], tiles=4, tilings=3, offset='random')], seed=8)

        assert any(list(a.encode(x)) != list(b.encode(x)) for x in grid)


class TestBounds:
    def test_clip_pins_out_of_range_inputs_to_edge_tiles(self):
        """With clip, inputs below the range use the first tile and inputs above use the last."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=4, bound='clip')])

        assert list(tc.encode([-0.5])) == [0]
        assert list(tc.encode([1.5])) == [3]

    # REGRESSION: the 4.x core used `% (tiles - 1)` under wrap, which made the last tile unreachable.
    def test_wrap_reaches_the_last_tile(self):
        """Under wrap with four tiles, x = 0.8 falls in the last tile (index 3), not a wrapped one."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=4, bound='wrap')])

        assert list(tc.encode([0.8])) == [3]

    def test_wrap_moves_an_offset_past_the_last_tile_to_the_first(self):
        """A tiling offset that pushes the cell past the last tile wraps to tile 0 instead of clipping."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=4, tilings=2, offset='cascade', bound='wrap')])

        assert list(tc.encode([0.9])) == [3, 4]

    def test_bound_can_be_set_per_dim(self):
        """A bound sequence applies wrap to one dim and clip to another in the same group."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=4, bound=['wrap', 'clip'])])

        # dim 0 wraps 1.25 to cell 1; dim 1 clips 1.5 to cell 3; index = 1 + 4 * 3
        assert list(tc.encode([1.25, 1.5])) == [13]

    @pytest.mark.parametrize('bound', ['clip', 'wrap'])
    def test_single_tile_is_always_cell_zero(self, bound: Bound):
        """With one tile per dim, any input lands in cell 0 of each tiling under either bound."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=1, tilings=2, offset='cascade', bound=bound)])

        for x in ([-1.0], [0.3], [2.0]):
            assert list(tc.encode(x)) == [0, 1]


class TestGroups:
    def test_groups_concatenate_in_declaration_order(self):
        """Each group occupies its own index block, laid out in the order the tilings are given."""
        tc = TileCoder(2, [Tiling(dims=[0], tiles=2), Tiling(dims=[1], tiles=3)])

        assert tc.features() == 5
        assert list(tc.encode([0.6, 0.7])) == [1, 4]


class TestDenseOutput:
    def test_encode_dense_places_scaled_values_at_active_indices(self):
        """encode_dense puts 1 / tilings at each active index and zero elsewhere."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=2, tilings=2)])

        dense = tc.encode_dense([0.3])

        assert dense.shape == (4,)
        assert np.allclose(dense, [0.5, 0.0, 0.0, 0.5])

    def test_scale_output_off_uses_unit_values(self):
        """With scale_output off, active entries are 1.0 regardless of the number of tilings."""
        tc = TileCoder(1, [Tiling(dims=[0], tiles=2, tilings=2)], scale_output=False)

        assert tc.value() == 1.0
        assert np.allclose(tc.encode_dense([0.3]), [1.0, 0.0, 0.0, 1.0])

    def test_value_is_inverse_of_active_when_scaled(self):
        """With scale_output on, value() is 1 / active() so each encoding sums to one."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=3, tilings=4)])

        assert tc.value() == 0.25

    def test_encode_dense_matches_encode(self):
        """Dense output is nonzero exactly at the sparse indices and carries value() there."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=3, tilings=2), Tiling(dims=[1], tiles=5)])
        x = [0.42, 0.87]

        indices = tc.encode(x)
        dense = tc.encode_dense(x)

        assert dense.shape == (tc.features(),)
        assert set(np.flatnonzero(dense)) == set(indices.tolist())
        assert np.allclose(dense[indices], tc.value())


class TestInputRanges:
    def test_inputs_are_scaled_by_their_own_range(self):
        """Each dim is normalized by its own (lo, hi) before cell lookup."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)], input_ranges=[(-1, 1), (2.1, 4.1)])

        # u = (0.75, 0.5) -> cells (1, 1) -> index 1 + 2 * 1
        assert list(tc.encode([0.5, 3.1])) == [3]

    def test_none_range_defaults_to_unit_interval(self):
        """A None range leaves that dim on the unit interval while other dims use their own range."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)], input_ranges=[None, (0, 10)])

        # u = (0.6, 0.5) -> cells (1, 1) -> index 3
        assert list(tc.encode([0.6, 5.0])) == [3]


class TestDiscrete:
    def test_discrete_dim_crosses_a_continuous_dim(self):
        """A discrete dim with cardinality 3 multiplies the continuous cells by 3, its value as the higher digit."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)], discrete={1: 3})

        assert tc.features() == 6
        assert list(tc.encode([0.2, 0])) == [0]
        assert list(tc.encode([0.2, 1])) == [2]
        assert list(tc.encode([0.7, 2])) == [5]

    def test_discrete_dim_ignores_tiles_range_and_offsets(self):
        """A discrete dim's tiles entry and input range are unused, and offsets only shift the continuous dims."""
        tc = TileCoder(
            2,
            [Tiling(dims=[0, 1], tiles=[2, 99], tilings=2)],
            input_ranges=[None, (5, 10)],
            discrete={1: 3},
        )

        assert tc.features() == 2 * 2 * 3
        # dim 0 offset for tiling 1 is 0.25, so 0.3 lands in cell 1 there
        assert list(tc.encode([0.3, 2])) == [4, 11]

    @pytest.mark.parametrize('action', [-1.0, 3.0, 1.5])
    def test_discrete_value_outside_its_cardinality_is_rejected(self, action: float):
        """Discrete values must be integers in [0, cardinality) and anything else raises ValueError."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)], discrete={1: 3})

        with pytest.raises(ValueError, match='discrete input dim 1'):
            tc.encode([0.2, action])

    def test_discrete_key_outside_the_input_dims_is_rejected(self):
        """A discrete mapping can only name dims that exist."""
        with pytest.raises(ValueError, match='outside the 2 input dims'):
            TileCoder(2, [Tiling(dims=[0], tiles=2)], discrete={2: 3})

    def test_discrete_cardinality_must_be_positive(self):
        """A discrete dim needs at least one value."""
        with pytest.raises(ValueError, match='at least 1'):
            TileCoder(2, [Tiling(dims=[0, 1], tiles=2)], discrete={1: 0})


class TestHashing:
    def test_hashed_indices_stay_inside_their_group_block(self):
        """Every hashed index lands in its group's [base, base + hash_size) block after the exact group before it."""
        tc = TileCoder(
            3,
            [Tiling(dims=[0], tiles=2), Tiling(dims=[0, 1, 2], tiles=10, tilings=3, hash_size=5)],
        )
        states = np.random.default_rng(0).random((200, 3))

        for x in states:
            indices = tc.encode(x)
            assert indices.shape == (4,)
            assert 0 <= indices[0] < 2
            assert np.all((indices[1:] >= 2) & (indices[1:] < 2 + 5))

    def test_hashed_encoding_is_deterministic_across_coders(self):
        """The same state gives the same hashed indices from independently built coders."""
        groups = [Tiling(dims=[0, 1], tiles=8, tilings=4, hash_size=64)]
        a = TileCoder(2, groups)
        b = TileCoder(2, groups)

        for x in ([0.1, 0.9], [0.5, 0.5], [0.33, 0.71]):
            assert list(a.encode(x)) == list(b.encode(x))

    def test_features_sum_hashed_and_exact_group_sizes(self):
        """features() adds each hashed group's hash_size and each exact group's tilings times cells."""
        tc = TileCoder(
            2,
            [Tiling(dims=[0, 1], tiles=3, tilings=2, hash_size=5), Tiling(dims=[0], tiles=4, tilings=3)],
        )

        assert tc.features() == 5 + 3 * 4
        assert tc.active() == 2 + 3

    def test_full_group_over_thirty_dims_is_only_constructible_when_hashed(self):
        """A 100-tile cross of 30 dims overflows an exact index space, so only the hashed form is accepted."""
        with pytest.raises(ValueError):
            TileCoder(30, [Tiling(dims=range(30), tiles=100)])

        tc = TileCoder(30, [Tiling(dims=range(30), tiles=100, hash_size=1000)])

        assert tc.features() == 1000
        indices = tc.encode(np.full(30, 0.5))
        assert indices.shape == (1,)
        assert 0 <= indices[0] < 1000


class TestBatch:
    def test_batch_matches_stacked_single_states(self):
        """Encoding a small batch returns the same rows as encoding each state alone."""
        tc = TileCoder(3, [Tiling(dims=[0, 1, 2], tiles=4, tilings=2), Tiling(dims=[0], tiles=3)])
        states = np.random.default_rng(1).random((5, 3))

        batch = tc.encode(states)

        assert batch.shape == (5, tc.active())
        assert np.array_equal(batch, np.stack([tc.encode(x) for x in states]))

    def test_large_batch_takes_the_parallel_path_and_matches_singles(self):
        """A batch above the parallel threshold encodes every row identically to single-state calls."""
        tc = TileCoder(3, [Tiling(dims=[0, 1, 2], tiles=4, tilings=2), Tiling(dims=[0], tiles=3)])
        states = np.random.default_rng(2).random((3000, 3))

        batch = tc.encode(states)

        assert batch.shape == (3000, tc.active())
        assert np.array_equal(batch, np.stack([tc.encode(x) for x in states]))

    def test_batch_error_names_the_offending_row(self):
        """A bad state in the middle of a large batch is reported by its row number."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)])
        states = np.random.default_rng(3).random((3000, 2))
        states[2500, 1] = np.nan

        with pytest.raises(ValueError, match='row 2500'):
            tc.encode(states)

    def test_empty_batch_gives_zero_rows(self):
        """A (0, dims) batch encodes to (0, active) indices and (0, features) dense rows."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2, tilings=3)])
        empty = np.zeros((0, 2))

        assert tc.encode(empty).shape == (0, 3)
        assert tc.encode_dense(empty).shape == (0, tc.features())

    def test_encode_dense_batch_matches_stacked_single_dense(self):
        """Dense batch rows equal the dense encodings of each state."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=3, tilings=2)])
        states = np.random.default_rng(4).random((7, 2))

        batch = tc.encode_dense(states)

        assert np.allclose(batch, np.stack([tc.encode_dense(x) for x in states]))

    def test_encode_dense_accumulates_hash_collisions(self):
        """Tilings hashed into the same slot each add their value, single or batched.

        With one slot every tiling collides, so the slot holds the full active mass.
        """
        tc = TileCoder(1, [Tiling(dims=[0], tiles=4, tilings=3, hash_size=1)], scale_output=False)

        assert np.allclose(tc.encode_dense([0.5]), [3.0])
        assert np.allclose(tc.encode_dense([[0.1], [0.9]]), [[3.0], [3.0]])


class TestGroupHelpers:
    def test_singletons_make_one_group_per_dim(self):
        """singletons yields one single-dim group for each dim, in order."""
        groups = singletons(range(3), 8, 4)

        assert [g.dims for g in groups] == [(0,), (1,), (2,)]
        assert all(g.tilings == 4 for g in groups)

    def test_pairs_make_one_group_per_unordered_pair(self):
        """pairs yields one group for each unordered pair of dims, in combination order."""
        groups = pairs(range(3), 8, 1)

        assert [g.dims for g in groups] == [(0, 1), (0, 2), (1, 2)]

    def test_full_makes_one_group_over_all_dims(self):
        """full yields a single group that crosses every dim."""
        groups = full(range(3), 8, 1)

        assert [g.dims for g in groups] == [(0, 1, 2)]

    def test_include_dims_are_appended_with_unit_tiles(self):
        """Included dims come after the generated dims and get a single tile, since they are expected to be discrete."""
        groups = pairs(range(3), 8, 1, include=[3])

        assert [g.dims for g in groups] == [(0, 1, 3), (0, 2, 3), (1, 2, 3)]
        assert all(g.tiles == [8, 8, 1] for g in groups)

    def test_options_are_forwarded_to_each_tiling(self):
        """Offset, bound and hash_size keyword arguments apply to every generated tiling."""
        groups = singletons(range(2), 8, 2, offset='cascade', bound='wrap', hash_size=16)

        assert all(g.offset == 'cascade' and g.bound == 'wrap' and g.hash_size == 16 for g in groups)
        assert TileCoder(2, groups).features() == 2 * 16

    def test_singletons_with_an_action_dim_encode_one_block_per_dim(self):
        """Crossing each continuous dim with a discrete action gives one index block per dim, each in its own range."""
        tc = TileCoder(5, singletons(range(4), 8, 4, include=[4]), discrete={4: 3})

        indices = tc.encode([0.1, 0.5, 0.9, 0.3, 2])

        assert tc.features() == 4 * 4 * 8 * 3
        assert indices.shape == (16,)
        for g in range(4):
            block = indices[4 * g:4 * g + 4]
            assert np.all((block >= 96 * g) & (block < 96 * (g + 1)))


class TestPickling:
    def test_tile_coder_round_trip_keeps_random_discrete_and_hashed_encodings(self):
        """A pickled coder with random offsets, a discrete dim and a hashed group encodes every state as before."""
        tc = TileCoder(
            3,
            [
                Tiling(dims=[0, 1], tiles=4, tilings=3, offset='random'),
                Tiling(dims=[0, 2], tiles=5, hash_size=20),
            ],
            discrete={2: 3},
            seed=11,
        )
        restored = pickle.loads(pickle.dumps(tc))

        assert restored.features() == tc.features()
        assert restored.active() == tc.active()
        for x0 in np.linspace(0, 1, 6):
            for x1 in np.linspace(0, 1, 6):
                for action in range(3):
                    state = [x0, x1, action]
                    assert list(restored.encode(state)) == list(tc.encode(state))

    def test_bare_core_round_trip_keeps_its_encoding(self):
        """A TileCoderCore rebuilt from its pickle reports the same sizes and indices."""
        core = TileCoderCore(
            [0.0],
            [1.0],
            [
                {
                    'inputs': [0],
                    'tiles': [4],
                    'wrap': [True],
                    'discrete': [False],
                    'tilings': 2,
                    'offsets': [0.0, 0.125],
                    'hash_size': None,
                },
            ],
        )
        restored = pickle.loads(pickle.dumps(core))

        assert restored.features() == core.features()
        assert list(restored.encode(np.array([0.9]))) == list(core.encode(np.array([0.9])))


class TestValidation:
    def test_empty_tiling_list_is_rejected(self):
        """A coder with no tilings has nothing to encode and is refused up front."""
        with pytest.raises(ValueError, match='at least one Tiling'):
            TileCoder(2, [])

    def test_empty_dims_in_a_tiling_is_rejected(self):
        """A group must cross at least one input dim."""
        with pytest.raises(ValueError, match='must not be empty'):
            TileCoder(2, [Tiling(dims=[], tiles=2)])

    def test_tiles_sequence_must_match_dims(self):
        """Per-dim tiles must have one entry for each crossed dim."""
        with pytest.raises(ValueError, match='tiles has 1 entries for 2 dims'):
            TileCoder(2, [Tiling(dims=[0, 1], tiles=[2])])

    def test_zero_tiles_is_rejected(self):
        """Each dim needs at least one tile."""
        with pytest.raises(ValueError, match='at least 1'):
            TileCoder(1, [Tiling(dims=[0], tiles=0)])

    def test_bound_sequence_must_match_dims(self):
        """Per-dim bounds must have one entry for each crossed dim."""
        with pytest.raises(ValueError, match='bound has 1 entries for 2 dims'):
            TileCoder(2, [Tiling(dims=[0, 1], tiles=2, bound=['clip'])])

    def test_unknown_bound_name_is_rejected(self):
        """Only clip and wrap are valid bounds."""
        with pytest.raises(ValueError, match="unknown bound 'bounce'"):
            TileCoder(1, [Tiling(dims=[0], tiles=2, bound=cast(Bound, 'bounce'))])

    def test_unknown_offset_name_is_rejected(self):
        """Only the four named offset strategies are valid."""
        with pytest.raises(ValueError, match="unknown offset 'bogus'"):
            TileCoder(1, [Tiling(dims=[0], tiles=2, offset=cast(Offset, 'bogus'))])

    def test_input_ranges_length_must_match_dims(self):
        """Ranges are given for every input dim or not at all."""
        with pytest.raises(ValueError, match='input_ranges has 1 entries for 2 dims'):
            TileCoder(2, [Tiling(dims=[0], tiles=2)], input_ranges=[(0, 1)])

    def test_group_dim_outside_the_input_is_rejected(self):
        """A group that references a dim beyond the input size is refused by the core."""
        with pytest.raises(ValueError):
            TileCoder(2, [Tiling(dims=[5], tiles=2)])

    def test_encode_rejects_input_that_is_neither_a_state_nor_a_batch(self):
        """encode accepts a 1-D state or a 2-D batch and refuses anything with more axes."""
        tc = TileCoder(2, [Tiling(dims=[0, 1], tiles=2)])

        with pytest.raises(ValueError, match='got shape'):
            tc.encode(np.zeros((1, 1, 2)))
