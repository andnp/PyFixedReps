# PyFixedReps
Short for: Python Fixed Representations.

PyFixedReps provides fixed (non-neural) representations for linear function approximation in reinforcement learning: tile coding, RBFs, Fourier and polynomial bases, random Fourier features, Kanerva coding, proto-value functions, and adaptive and incremental variants. The hot paths are in Rust. Each representation is configured once in Python and encodes states in batches.

[Benchmarks](https://andnp.github.io/PyFixedReps/dev/bench/)

## Install

```
pip install PyFixedReps-andnp==5.0.0
pip install "PyFixedReps-andnp[plot]"   # adds matplotlib for the plotting helpers
```

Requires Python 3.13 or newer. Free-threaded builds (3.14t and 3.15t) are supported. Pin the version in `requirements.txt` so that experiments stay reproducible.

## Quick start

A tile coder with two feature groups: singletons (each dim tiled alone) and pairs (both dims tiled together). The groups use different tile counts.

```python
import numpy as np
from PyFixedReps import TileCoder, pairs, singletons, sparse_add, sparse_dot

tilings = [
    *singletons([0, 1], tiles=8, tilings=4),
    *pairs([0, 1], tiles=4, tilings=4),
]
tc = TileCoder(2, tilings, input_ranges=[(-1.2, 0.5), (-0.07, 0.07)])
print(tc.features(), tc.active())  # 128 12
```

`encode` returns the indices of the active tiles, as `int64`. Each state activates one tile per tiling, so `active()` is 12 here. The value estimate and the TD update use these indices directly, without a dense vector:

```python
w = np.zeros(tc.features())
alpha, gamma = 0.1, 0.99

s = np.array([-1.1, 0.03])
s_next = np.array([-1.0, 0.02])
idx = tc.encode(s)
idx_next = tc.encode(s_next)

v = sparse_dot(w, idx)
v_next = sparse_dot(w, idx_next)

reward = -1.0
delta = reward + gamma * v_next - v
sparse_add(w, idx, alpha * delta / tc.active())
```

Each active feature has weight 1, so `sparse_dot(w, idx)` equals `tc.encode_dense(s) @ w`. Dividing the step size by `active()` makes one update move the estimate by `alpha * delta`. `sparse_add` accumulates duplicate indices, which occur with hashed tilings.

States can be batched. A `(N, dims)` input gives `(N, active)` indices, or `(N, features)` dense vectors from `encode_dense`:

```python
states = np.array([[-1.1, 0.03], [-0.5, 0.0]])
print(tc.encode(states).shape, tc.encode_dense(states).shape)  # (2, 12) (2, 128)
```

With `(features, actions)` weights and no `action`, `sparse_dot` returns one value per action, so a control agent can compare them directly:

```python
q = sparse_dot(np.zeros((tc.features(), 3)), idx)
print(q.shape)  # (3,)
```

## Representations

Every representation subclasses `BaseRepresentation` and implements `features()` and `encode(s)`. `encode` returns the representation's natural form:

- `TileCoder`, `Kanerva` and `IFDD` give the indices of their active binary features (`int64`).
- `AdaptiveTileCoder` gives the index of the one active tile.
- `RBF`, `Fourier`, `Polynomial`, `RandomFourier` and `ProtoValueFunctions` give a dense `float64` vector.

A suffix names the other form: `encode_dense` on `TileCoder` and `Kanerva`, and `encode_sparse` (indices and values) on `RBF` with `k_nearest`. A `(N, dims)` batch gives one row per state, except for `IFDD`, whose rows differ in length and come back as a list.

## Tile coder

`TileCoder(dims, tilings, *, input_ranges, discrete, seed)` takes a list of `Tiling` groups. Each group crosses some input dims with a number of tiles per dim, and contributes `tilings` active tiles per state.

```python
import numpy as np
from PyFixedReps import Tiling, TileCoder

# One group over both dims, 8 tiles per dim, 4 tilings. Dim 1 is an angle and wraps.
tc = TileCoder(
    2,
    [Tiling(dims=(0, 1), tiles=8, tilings=4, offset='cascade', bound=('clip', 'wrap'))],
    input_ranges=[(-1.0, 1.0), (0.0, 2 * np.pi)],
)
```

The helpers `singletons`, `pairs` and `full` build groups for every single dim, every pair of dims, or all dims together. Each takes `include=` to append dims, such as a discrete action, to every group.

Options:

- `tiles`: an int, or one value per dim in `dims`.
- `tilings`: the number of offset tilings in the group.
- `offset`: `'asymmetric'` (default, Sutton & Barto §9.5.4), `'cascade'`, `'even'`, or `'random'`. Random offsets use `seed`.
- `bound`: `'clip'` (default) clamps out-of-range values to the edge tiles. `'wrap'` treats the dim as periodic. Set per dim with a sequence.
- `hash_size`: maps the group into this many slots instead of its exact index space. Collisions are allowed.
- `input_ranges`: `(min, max)` per dim. Values are scaled to `[0, 1]` before tiling. `None` entries default to `(0, 1)`.
- `discrete`: maps a dim to its cardinality. Discrete dims must be integers in `[0, m)`. They take no offset and no scaling, and their `tiles` value is ignored.
- `seed`: seeds random offsets.

Hashed groups and discrete dims:

```python
import numpy as np
from PyFixedReps import Tiling, TileCoder, pairs

# Hashing maps this group into 1024 slots.
hashed = TileCoder(2, [Tiling(dims=(0, 1), tiles=32, tilings=8, hash_size=1024)])
print(hashed.features())  # 1024

# Dim 2 is an action in {0, 1, 2}. It is crossed with dims 0 and 1 without tiling.
sa = TileCoder(3, [*pairs([0, 1], tiles=8, tilings=4, include=[2])], discrete={2: 3})
sa_idx = sa.encode(np.array([0.2, 0.4, 2]))
```

Random offsets, with a seed for reproducibility:

```python
from PyFixedReps import Tiling, TileCoder

rnd = TileCoder(2, [Tiling(dims=(0, 1), tiles=8, tilings=4, offset='random')], seed=0)
```

`TileCoder` pickles, including its random offsets.

## RBF

`RBF(centers, width, *, k_nearest=None)` computes `exp(-Σ_d ((x_d - c_d) / w_d)²)` for each center. `width` is a scalar, or one value per dim.

```python
import numpy as np
from PyFixedReps import RBF

centers = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
rbf = RBF(centers, width=0.3)
phi = rbf.encode(np.array([0.4, 0.6]))  # dense, shape (3,)

# Keep only the 2 most active centers. encode_sparse returns (indices, values).
sparse_rbf = RBF(centers, width=[0.3, 0.1], k_nearest=2)
idx, values = sparse_rbf.encode_sparse(np.array([0.4, 0.6]))
```

Use RBFs for smooth local features in low-dimensional spaces. Use `k_nearest` when you want sparse updates over many centers.

## Fourier basis

`Fourier(dims, order, *, input_ranges, max_coupling)` computes `cos(π c·u)` for each coefficient vector `c` in `{0..order}^dims`. `max_coupling` limits how many dims a term may use. `None` allows all of them.

```python
import numpy as np
from PyFixedReps import Fourier

fourier = Fourier(2, order=3, input_ranges=[(0.0, 10.0), (-1.0, 1.0)])
phi = fourier.encode(np.array([5.0, 0.0]))  # dense, shape (16,)
step_scale = fourier.learning_rate_scale()  # 1 / ||c|| per feature
```

Use the Fourier basis for smooth value functions. Multiply the step size per feature by `learning_rate_scale()` as in Konidaris et al. (2011).

## Polynomial basis

`Polynomial(dims, order, *, input_ranges, max_coupling)` computes the products `Π_d u_d^{c_d}`. It shares its coefficient generator with `Fourier`.

```python
import numpy as np
from PyFixedReps import Polynomial

poly = Polynomial(2, order=2, max_coupling=1)
phi = poly.encode(np.array([0.3, 0.8]))  # dense, shape (5,)
```

Use polynomials for smooth, low-order structure, as in Sutton & Barto §9.5.1.

## Random Fourier features

`RandomFourier(dims, features, width, *, input_ranges, seed)` approximates a Gaussian kernel with `features` random cosine features.

```python
from PyFixedReps import RandomFourier

rff = RandomFourier(2, features=200, width=0.2, seed=0)
phi = rff.encode([0.3, 0.8])  # dense, shape (200,)
```

Use random Fourier features when you want a fixed-size approximation of a Gaussian kernel in higher dimensions.

## Kanerva coding

`Kanerva(dims, prototypes, *, k_nearest, input_ranges, seed, metric)` places prototypes in the unit cube, either sampled (`prototypes` is an int) or supplied as an array. Each state activates its `k_nearest` closest prototypes.

```python
import numpy as np
from PyFixedReps import Kanerva

kan = Kanerva(2, prototypes=500, k_nearest=8, seed=0)
idx = kan.encode(np.array([0.3, 0.8]))  # int64 indices, shape (8,)
dense = kan.encode_dense(np.array([0.3, 0.8]))  # 1.0 on the active prototypes
```

Use Kanerva coding when you want a fixed number of active features regardless of dimension.

## Adaptive tile coder

`AdaptiveTileCoder` learns its own partition. It starts from a grid, and it splits a leaf in half along one dim when its value estimate stops changing, following Whiteson, Taylor & Stone (2007). The caller supplies the target, so the coder works model-free.

```python
import numpy as np
from PyFixedReps import AdaptiveTileCoder

atc = AdaptiveTileCoder(1, input_ranges=[(0.0, 1.0)], patience=20)
xs = np.linspace(0.0, 1.0, 101)
for _ in range(5):
    for x in xs:
        atc.update(np.array([x]), 1.0 if x > 0.5 else 0.0, alpha=0.2)

print(atc.features())  # 5
print(round(atc.value(np.array([0.9])), 3))  # 1.0
```

`criterion='policy'` splits on changes to the greedy action instead. Feed it successor states and rewards with `observe_policy(successors, rewards, gamma)`.

Use it when the right resolution varies across the state space, such as near a sharp step in the value function.

## iFDD

`IFDD(base, *, threshold, max_features)` expands a binary base representation, such as a tile coder, with conjunctions of its features. It discovers them online, from TD errors (Geramifard et al., 2011).

```python
import numpy as np
from PyFixedReps import IFDD, TileCoder, singletons, sparse_dot

base = TileCoder(2, singletons([0, 1], tiles=4, tilings=2))
ifdd = IFDD(base, threshold=0.5)
w = np.zeros(ifdd.features())

x = np.array([0.2, 0.7])
td_error = 1.0
added = ifdd.discover(x, td_error)  # rows of [new, parent_g, parent_h]
w = ifdd.grow(w, added)             # each new weight starts at θ_g + θ_h

value = sparse_dot(w, ifdd.encode(x))
```

Call `discover` on the state you just updated, with its TD error. Then call `ifdd.grow` before the next update, so that the weights match the new feature count. `encode` returns a variable-length index array for each state.

Use iFDD when a linear learner needs conjunctions of base features but you do not know which ones matter.

## Proto-value functions

`ProtoValueFunctions.fit(samples, *, features, neighbors, input_ranges)` builds a kNN graph over sample states and takes the smallest eigenvectors of its normalised Laplacian (Mahadevan & Maggioni, 2007). `encode` extends the features to new states with the Nyström method.

```python
import numpy as np
from PyFixedReps import ProtoValueFunctions

g = np.linspace(0.0, 1.0, 20)
samples = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
pvf = ProtoValueFunctions.fit(samples, features=16, neighbors=10)
phi = pvf.encode(np.array([0.3, 0.8]))  # dense, shape (16,)
```

Fitting takes a dense eigendecomposition, so use it for up to a few thousand samples.

## Eligibility traces

`SparseTraces(features, *, kind, threshold)` stores traces sparsely. `kind` is `'accumulating'` (default) or `'replacing'`. `add(idx, values)` takes one value per index, or 1 for each index when `values` is omitted. Entries below `threshold` are pruned. The step order is decay, add, then apply.

```python
import numpy as np
from PyFixedReps import SparseTraces, TileCoder, Tiling, sparse_dot

tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4, tilings=4)])
w = np.zeros(tc.features())
gamma, lam, alpha = 0.99, 0.9, 0.1
traces = SparseTraces(tc.features(), kind='replacing')

s, s_next = np.array([0.2, 0.7]), np.array([0.3, 0.6])
idx, idx_next = tc.encode(s), tc.encode(s_next)
delta = 1.0 + gamma * sparse_dot(w, idx_next) - sparse_dot(w, idx)

traces.decay(gamma * lam)
traces.add(idx)
traces.apply(w, alpha * delta)
```

## Plotting

Install the `plot` extra. The plotting helpers live in `PyFixedReps.plot`.

```python
import matplotlib.pyplot as plt
import numpy as np
from PyFixedReps import AdaptiveTileCoder, RBF, Tiling, TileCoder
from PyFixedReps.plot import plot_features, plot_partition, plot_tilings

plot_tc = TileCoder(2, [Tiling(dims=(0, 1), tiles=4, tilings=3)], input_ranges=[(0.0, 1.0), (0.0, 1.0)])
plot_rbf = RBF(np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]), width=0.3)

atc2d = AdaptiveTileCoder(2, patience=5)
rng = np.random.default_rng(0)
for x in rng.random((2000, 2)):
    atc2d.update(x, float(x[0] > 0.5), alpha=0.2)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
plot_tilings(plot_tc, ax=axes[0])                 # tile boundaries of every tiling
plot_features(plot_rbf, feature=1, ax=axes[1])    # one feature over a 2-D slice
plot_partition(atc2d, ax=axes[2])                 # adaptive leaves, coloured by value
fig.savefig('representations.png')
```

- `plot_tilings(tc, *, dims, extent, at, resolution, ax)` draws tile boundaries for a 2-D tile coder.
- `plot_features(rep, *, feature, dims, extent, at, resolution, ax, cmap)` draws one feature as a heatmap.
- `plot_partition(atc, *, dims, ax, cmap)` draws the leaves of a 2-D `AdaptiveTileCoder`.

## Migrating from 4.x

4.x exposed `TileCoder` (configured by `TileCoderConfig` or a dict), `RBF` (a params dict), and `BaseRepresentation`. 5.0 removes the old configuration objects and does not keep aliases.

| 4.x | 5.0 |
|-----|-----|
| `TileCoder(TileCoderConfig(tiles=, tilings=, dims=))` | `TileCoder(dims, [Tiling(dims=(...), tiles=, tilings=)])`, or `singletons` / `pairs` / `full` |
| `TileCoderConfig.offset`, default `'cascade'` | `Tiling(offset=...)`, default `'asymmetric'`. Pass `offset='cascade'` to keep the old offsets |
| `TileCoderConfig.bound` | `Tiling(bound=...)` |
| `TileCoderConfig.input_ranges` | `TileCoder(..., input_ranges=...)` |
| `TileCoderConfig.scale_output` | removed. Divide the step size by `tc.active()` |
| `BaseRepresentation` with only `encode` | `BaseRepresentation` is an abstract base class; subclasses implement `features()` and `encode()` |
| `TileCoder(config, rng)` with a `RandomState` | `TileCoder(..., seed=...)` |
| `encode(s)` returns a dense vector | `encode(s)` returns active indices (`int64`). Use `encode_dense(s)` for the dense vector |
| `get_indices(s)` | `encode(s)` |
| `RBF({'centers': ..., 'width': ...})` | `RBF(centers, width)`. `encode` takes no action argument |
| `RBF.centers`, `RBF.width` | removed. Keep the arrays passed to the constructor |
| numba JIT (`try2jit`) | removed. The RBF kernel is in Rust |
| `get_tc_indices` | removed |
| Python 3.10 to 3.12 | Python 3.13 or newer |

The 5.0 equivalent of the old default tile coder:

```python
from PyFixedReps import Tiling, TileCoder

tc = TileCoder(
    2,
    [Tiling(dims=(0, 1), tiles=2, tilings=4, offset='cascade')],
    input_ranges=[(-1.2, 0.5), (-0.07, 0.07)],
)
print(tc.features())  # 16
```

## References

- Sutton & Barto (2018). *Reinforcement Learning: An Introduction*, 2nd ed., §9.5. Asymmetric offsets are `TileCoder` with `offset='asymmetric'`, and the polynomial basis is `Polynomial`.
- Whiteson, Taylor & Stone (2007). *Adaptive Tile Coding for Value Function Approximation*. UT Austin AI-TR-07-339. Implemented by `AdaptiveTileCoder`.
- Sherstov & Stone (2005). *Function Approximation via Tile Coding: Automating Parameter Choice*. SARA. Background for choosing tile counts. No class implements it directly.
- Konidaris, Osentoski & Thomas (2011). *Value Function Approximation in Reinforcement Learning Using the Fourier Basis*. AAAI. Implemented by `Fourier`.
- Geramifard, Doshi, Redding, Roy & How (2011). *Online Discovery of Feature Dependencies*. ICML. Implemented by `IFDD`.
- Rahimi & Recht (2007). *Random Features for Large-Scale Kernel Machines*. NeurIPS. Implemented by `RandomFourier`.
- Mahadevan & Maggioni (2007). *Proto-value Functions*. JMLR. Implemented by `ProtoValueFunctions`.
- Kanerva (1988). *Sparse Distributed Memory*. MIT Press. Implemented by `Kanerva`.

## Development

```
uv sync
uv run maturin develop --release
uv run pytest
uv run ruff check .
uv run pyright
uv run pyrefly check
```

`cargo test` links against libpython, so point `PYO3_PYTHON` at the project's interpreter:

```
PYO3_PYTHON=$(uv run python -c 'import sys; print(sys.executable)') cargo test
```
