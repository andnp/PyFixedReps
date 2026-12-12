import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from PyFixedReps import RBF, AdaptiveTileCoder, BaseRepresentation, TileCoder, Tiling
from PyFixedReps.plot import plot_features, plot_partition, plot_tilings


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def step_coder(seed: int) -> AdaptiveTileCoder:
    coder = AdaptiveTileCoder(2, input_ranges=[(0, 1), (0, 1)], patience=50)
    rng = np.random.default_rng(seed)
    for _ in range(20_000):
        x = rng.random(2)
        coder.update(x, float(x[0] >= 0.3), 0.1)
    return coder


class Identity(BaseRepresentation):
    def features(self):
        return 2

    def encode(self, s):
        return np.asarray(s, dtype=np.float64)


def rectangle_containing(ax: Axes, point: tuple[float, float]) -> Rectangle:
    for patch in ax.patches:
        assert isinstance(patch, Rectangle)
        x, y = patch.get_xy()
        if x <= point[0] < x + patch.get_width() and y <= point[1] < y + patch.get_height():
            return patch
    raise AssertionError(f'no tile contains {point}')


class TestPlotTilings:
    def test_returns_the_given_axes(self):
        """The plot is drawn onto the axes the caller passes in, and that same axes is returned."""
        tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4, tilings=3)], input_ranges=[(0, 1), (0, 1)])
        ax = plt.figure().gca()

        assert plot_tilings(tc, ax=ax) is ax

    def test_draws_one_layer_per_tiling_in_its_own_colour(self):
        """Each of the three tilings is drawn as its own image in a colour no other tiling uses."""
        tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4, tilings=3)], input_ranges=[(0, 1), (0, 1)])
        ax = plt.figure().gca()

        plot_tilings(tc, ax=ax, resolution=64)

        layers = [np.asarray(image.get_array()) for image in ax.get_images()]
        assert len(layers) == 3
        colours = [np.unique(layer[layer[..., 3] > 0], axis=0) for layer in layers]
        assert all(len(c) == 1 for c in colours)
        assert len({tuple(c[0]) for c in colours}) == 3

    def test_boundary_sits_where_the_tile_index_changes(self):
        """With two tiles on dim 0 and one on dim 1, the only boundary is the vertical edge at 0.5."""
        tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=[2, 1])], input_ranges=[(0, 1), (0, 1)])
        ax = plt.figure().gca()
        resolution = 128

        plot_tilings(tc, ax=ax, resolution=resolution)

        marked = np.asarray(ax.get_images()[0].get_array())[..., 3] > 0
        xs = np.linspace(0, 1, resolution)
        left_of_edge = int(np.nonzero(xs < 0.5)[0][-1])
        assert np.nonzero(marked.any(axis=0))[0].tolist() == [left_of_edge]

    def test_limits_and_labels_follow_the_extent(self):
        """Axis limits match the requested extent and axes are labelled with the plotted input dims."""
        tc = TileCoder(3, [Tiling(dims=(1, 2), tiles=2)], input_ranges=[(0, 1)] * 3)
        ax = plt.figure().gca()

        plot_tilings(tc, dims=(1, 2), extent=((-1.0, 2.0), (0.0, 5.0)), at=[0.0, 0.0, 0.0], ax=ax)

        assert ax.get_xlim() == (-1.0, 2.0)
        assert ax.get_ylim() == (0.0, 5.0)
        assert ax.get_xlabel() == 'x1'
        assert ax.get_ylabel() == 'x2'

    def test_none_axes_uses_the_current_axes(self):
        """Passing no axes draws onto the figure's current axes."""
        tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4)], input_ranges=[(0, 1), (0, 1)])
        current = plt.figure().gca()

        assert plot_tilings(tc) is current


class TestPlotPartition:
    def test_draws_one_rectangle_per_tile(self):
        """Every leaf of the adaptive partition, after splitting, is drawn as one rectangle."""
        coder = step_coder(seed=0)
        ax = plt.figure().gca()

        plot_partition(coder, ax=ax)

        rectangles = [patch for patch in ax.patches if isinstance(patch, Rectangle)]
        assert coder.features() > 2
        assert len(rectangles) == coder.features()

    def test_colours_tiles_by_their_value(self):
        """Tiles that predict 0 and tiles that predict 1 are coloured at the two ends of the colormap."""
        coder = step_coder(seed=0)
        ax = plt.figure().gca()
        viridis = plt.get_cmap('viridis')

        plot_partition(coder, ax=ax)

        low = rectangle_containing(ax, (0.1, 0.5)).get_facecolor()
        high = rectangle_containing(ax, (0.9, 0.5)).get_facecolor()
        assert np.allclose(low, viridis(0.0), atol=0.05)
        assert np.allclose(high, viridis(1.0), atol=0.05)

    def test_limits_match_the_coder_bounds(self):
        """The axes span the full input ranges that the partition covers."""
        coder = step_coder(seed=0)
        ax = plt.figure().gca()

        plot_partition(coder, ax=ax)

        assert ax.get_xlim() == pytest.approx((0.0, 1.0))
        assert ax.get_ylim() == pytest.approx((0.0, 1.0))

    def test_rejects_a_coder_that_is_not_two_dimensional(self):
        """A partition over three input dims cannot be drawn on a plane, so plotting it raises."""
        coder = AdaptiveTileCoder(3, input_ranges=[(0, 1)] * 3)

        with pytest.raises(ValueError):
            plot_partition(coder, ax=plt.figure().gca())


class TestPlotFeatures:
    def test_sparse_features_draw_a_binary_image(self):
        """A sparse tile coder's feature image holds only 0 and 1, with the feature's tiles marked as 1."""
        tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4, tilings=2)], input_ranges=[(0, 1), (0, 1)])
        feature = int(tc.encode([0.1, 0.1])[0])
        ax = plt.figure().gca()

        plot_features(tc, feature=feature, resolution=64, ax=ax)

        image = np.asarray(ax.get_images()[0].get_array())
        assert set(np.unique(image).tolist()) == {0.0, 1.0}

    def test_dense_features_match_the_encoded_column_on_the_grid(self):
        """A dense basis draws the chosen feature's encoded value at each grid point, with y increasing upward."""
        rbf = RBF(np.random.default_rng(1).random((25, 2)), 0.2)
        resolution = 32
        ax = plt.figure().gca()

        plot_features(rbf, feature=7, resolution=resolution, ax=ax)

        xs, ys = np.meshgrid(np.linspace(0, 1, resolution), np.linspace(0, 1, resolution))
        expected = rbf.encode(np.column_stack([xs.ravel(), ys.ravel()]))[:, 7].reshape(resolution, resolution)
        assert np.allclose(np.asarray(ax.get_images()[0].get_array()), expected)

    @pytest.mark.parametrize('feature', [-1, 16])
    def test_feature_outside_the_representation_raises(self, feature: int):
        """Feature indices must address one of the representation's features."""
        tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4)], input_ranges=[(0, 1), (0, 1)])
        assert tc.features() == 16

        with pytest.raises(ValueError):
            plot_features(tc, feature=feature, ax=plt.figure().gca())

    def test_unsupported_encoding_raises_a_type_error(self):
        """A representation whose encode returns neither dense floats nor integer indices cannot be plotted."""

        class BooleanEncoder(BaseRepresentation):
            def encode(self, s):
                return np.zeros((np.asarray(s).shape[0], 1), dtype=bool)

            def features(self):
                return 1

        with pytest.raises(TypeError):
            plot_features(BooleanEncoder(), feature=0, ax=plt.figure().gca())


class TestPlotFeaturesContract:
    def test_identity_representation_plots_its_raw_coordinate(self):
        """A base-representation subclass is plotted by feature value over the grid, here the x coordinate."""
        ax = plt.figure().gca()

        plot_features(Identity(), feature=0, extent=((0.0, 1.0), (0.0, 1.0)), resolution=8, ax=ax)

        image = np.asarray(ax.get_images()[0].get_array())
        assert np.allclose(image, np.broadcast_to(np.linspace(0.0, 1.0, 8), (8, 8)))
