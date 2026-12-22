"""
BinEdges, and the functions that translate between the four representations of a sample.

This module must not import from `abstractionmapper.py`! ; the dependency is
one-directional (`abstractionmapper -> discretization`).
"""

import warnings
from collections.abc import Generator
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from gymnasium.spaces import Box, Discrete, MultiDiscrete
from numba import njit

from verigym.abstraction.types import Point, Interval, BinEdge, BinEdgeGenFunc

__all__ = [
    "BinEdge",
    "BinEdgeGenFunc",
    "BinEdges",
    "generate_box_bins",
    "centered_pow_bin",
    "generate_quantile_bins",
    "nvec_from_samples",
    "subview_iter",
]





# --- njit kernels ------------------------------------------------------------


@njit
def _orig_to_idx_njit(
    flat_sample: npt.NDArray, edges: npt.NDArray, ranges: npt.NDArray
) -> npt.NDArray:
    """Map a flat sample from R^d to per-dimension bin indices in N^d via binary search.

    Values outside the edges are clamped into the first / last bin; a value equal
    to the last edge (`high`) belongs to the last bin.

    Parameters
    ----------
    flat_sample : npt.NDArray
        Sample from R^d as a flattened numpy array or a flat view.
    edges : npt.NDArray
        Flat array of bin edges for every dimension, concatenated; indexed via `ranges`.
    ranges : npt.NDArray
        Array of `(start, end)` pairs. The i-th value of `flat_sample` is
        discretized using `edges[start:end]` with `(start, end) = ranges[i]`.

    Returns
    -------
    npt.NDArray
        Discretized sample in N^d, dtype int64, same shape as `flat_sample`.
        
    Note
    ----
    The function was previously named `_sample_to_discrete_idx`.
    """
    discrete_sample = np.empty(flat_sample.shape, dtype=np.int64)
    for idx, (value, range_) in enumerate(zip(flat_sample, ranges)):
        start, end = range_
        bin_edges = edges[start:end]
        bin_edge_idx = np.searchsorted(bin_edges, value)

        # Enforce values to be within observation space.
        last = end - start - 2
        if bin_edge_idx > last:
            bin_edge_idx = last
        elif bin_edges[bin_edge_idx] != value:  # round to the left bin if not exact
            bin_edge_idx -= 1
        bin_edge_idx = max(bin_edge_idx, 0)

        discrete_sample[idx] = bin_edge_idx
    return discrete_sample


@njit
def _orig_to_value_njit(
    flat_sample: npt.NDArray, edges: npt.NDArray, ranges: npt.NDArray
) -> npt.NDArray:
    """Map a flat sample from R^d onto the lower edge of its bin, staying in R^d.

    Same binary search as `_orig_to_idx_njit`, but the bin edge value is
    written out instead of its index.

    Parameters
    ----------
    flat_sample : npt.NDArray
        Sample from R^d as a flattened numpy array or a flat view.
    edges : npt.NDArray
        Flat array of bin edges for every dimension, concatenated; indexed via `ranges`.
    ranges : npt.NDArray
        Array of `(start, end)` pairs, as in `_orig_to_idx_njit`.

    Returns
    -------
    npt.NDArray
        Snapped sample in R^d, same shape as `flat_sample`.
        
    Note
    ----
    The function was previously named `_sample_to_discrete_values`.
    """
    discrete_sample = np.empty(flat_sample.shape)
    for idx, (value, range_) in enumerate(zip(flat_sample, ranges)):
        start, end = range_
        bin_edges = edges[start:end]
        bin_edge_idx = np.searchsorted(bin_edges, value)

        # Enforce values to be within observation space.
        last = end - start - 2
        if bin_edge_idx > last:
            bin_edge_idx = last
        elif bin_edges[bin_edge_idx] != value:  # round to the left bin if not exact
            bin_edge_idx -= 1
        bin_edge_idx = max(bin_edge_idx, 0)

        discrete_value = bin_edges[bin_edge_idx]
        discrete_sample[idx] = discrete_value
    return discrete_sample


# --- shared ravel/unravel helpers ---------------------------------------------
#
# Used by both `BinEdges` and `AbstractionMap`.


def _ravel(idx: npt.NDArray, nvec: npt.NDArray, start: npt.NDArray | int = 0) -> int:
    """
    Flatten per-dimension indices `idx` into a single index over `nvec`, C order.
    `start` is the per-dimension offset of `idx`, e.g. a gym space's `start`.
    """
    return int(np.ravel_multi_index(np.atleast_1d(idx).ravel() - start, nvec))


def _unravel(enum: int, nvec: npt.NDArray, start: npt.NDArray | int = 0) -> npt.NDArray:
    """
    Expand a flat index `enum` into per-dimension indices over `nvec`, C order.
    `start` is added back per dimension; inverse of `_ravel`.
    """
    return np.asarray(np.unravel_index(enum, nvec)) + start


# --- BinEdges ----------------------------------------------------------------


@dataclass(frozen=True)
class BinEdges:
    """A per-dimension binning of `space`, plus the conversions between representations.

    The four representations of a sample:

    - `O` (`orig`)  an arbitrary sample of the original space
    - `V` (`value`) a sample snapped onto bin edges; a finite subset of `O`
    - `I` (`idx`)   per-dimension bin indices; a sample of `MultiDiscrete(nvec)`
    - `E` (`enum`)  a single flat index; a sample of `Discrete(prod(nvec))`

    Because `V` lives inside the original space, `value_to_orig` is a dtype/shape
    cast rather than a real conversion, and `value_to_idx` is the same operation as
    `orig_to_idx`. 
    Six fundamental conversions: `orig_to_idx`, `orig_to_value`,
    `idx_to_value`, `idx_to_enum`, `enum_to_idx`, `value_to_orig`.
    The remaining conversions are compositions of these. 

    Attributes
    ----------
    space : Box
        The space this binning was built for. Populated for `Discrete` and
        `MultiDiscrete` inputs too, since `value_to_orig` needs a space.
    edges : npt.NDArray
        Flat concatenation of the bin edges of every dimension.
    ranges : npt.NDArray
        `(start, end)` index pairs into `edges`, one per flattened dimension.

    Notes
    -----
    The conversions are **methods** so that forward/backward maps handed to an
    `AbstractionMap` are bound methods (=picklable, as lambda funcs are not).
    """

    space: Box
    edges: npt.NDArray
    ranges: npt.NDArray

    def __getitem__(self, i: int) -> BinEdge:
        """Return the bin edges of the i-th flattened dimension.

        Parameters
        ----------
        i : int
            Index of the flattened dimension.

        Returns
        -------
        BinEdge
            The slice `edges[start:end]` with `(start, end) = ranges[i]`.
        """
        start, end = self.ranges[i]
        return self.edges[start:end]

    @cached_property
    def lengths(self) -> npt.NDArray:
        """Per-dimension number of bin edges as a flat 1-D array.

        `n` edges delimit `n - 1` bins; use `n_bins` for bin counts.
        """
        return self.ranges[:, 1] - self.ranges[:, 0]

    @cached_property
    def n_bins(self) -> npt.NDArray:
        """Per-dimension bin counts as a flat 1-D array (`lengths - 1`).
        """
        return self.lengths - 1

    @cached_property
    def nvec(self) -> npt.NDArray:
        """Per-dimension bin counts, reshaped to `space.shape`.

        For a `Discrete` space this is 0-d (`array(3)`, shape `()`), because it
        reshapes to `space.shape == ()`. Use `n_bins` instead when a flat array
        is needed, e.g. to build an abstract space.
        """
        return self.n_bins.reshape(self.space.shape)

    # -- forward conversions ------------------------------------------

    def orig_to_idx(self, x: npt.NDArray) -> npt.NDArray:
        """Map an original sample to per-dimension bin indices (O -> I).

        Parameters
        ----------
        x : npt.NDArray
            A sample of `space`.

        Returns
        -------
        npt.NDArray
            Bin indices, shape `space.shape`, integer dtype. A valid sample of
            `MultiDiscrete(self.n_bins)`.
        """
        flat = np.atleast_1d(x).ravel()
        idx = _orig_to_idx_njit(flat, self.edges, self.ranges)
        return idx.reshape(self.space.shape)

    def orig_to_value(self, x: npt.NDArray) -> npt.NDArray:
        """Discretize an original sample onto its bin edges (O -> V).

        Parameters
        ----------
        x : npt.NDArray
            A sample of `space`.

        Returns
        -------
        npt.NDArray
            The snapped sample, shape `space.shape`, float dtype. Still a
            member of the original space.
        """
        flat = np.atleast_1d(x).ravel()
        value = _orig_to_value_njit(flat, self.edges, self.ranges)
        return value.reshape(self.space.shape)

    def orig_to_enum(self, x: npt.NDArray) -> int:
        """Map an original sample to a single flat abstract index (O -> E).

        Composition of `idx_to_enum` and `orig_to_idx`.

        Parameters
        ----------
        x : npt.NDArray
            A sample of `space`.

        Returns
        -------
        int
            A flat index in `[0, prod(self.n_bins))`.
        """
        return self.idx_to_enum(self.orig_to_idx(x))

    def value_to_idx(self, x: npt.NDArray) -> npt.NDArray:
        """Map an already discretized sample to per-dimension bin indices (V -> I).

        Essentially the same operation as `orig_to_idx`: We are using a sample from the
        original space's dtype, so we can use the same `orig_to_idx` function.
        
        Note:
        Exists for clarity: so call sites can name the representation they hold.
        If you, as a user find it unnecessary, please provide the feedback.

        Parameters
        ----------
        x : npt.NDArray
            A sample of `space` already sitting on bin edges.

        Returns
        -------
        npt.NDArray
            Bin indices, shape `space.shape`.
        """
        return self.orig_to_idx(x)

    def value_to_enum(self, x: npt.NDArray) -> int:
        """Map a discretized sample to a single flat abstract index (V -> E).

        Parameters
        ----------
        x : npt.NDArray
            A sample of `space` already sitting on bin edges.

        Returns
        -------
        int
            A flat index in `[0, prod(self.n_bins))`.
        """
        return self.idx_to_enum(self.value_to_idx(x))

    def idx_to_enum(self, x: npt.NDArray) -> int:
        """Flatten per-dimension bin indices into a single enumerated index (I -> E).

        Parameters
        ----------
        x : npt.NDArray
            Bin indices, shape `space.shape`.

        Returns
        -------
        int
            `np.ravel_multi_index` of the raveled indices over `self.n_bins`.
        """
        return _ravel(x, self.n_bins)

    # -- backward conversions -------------------------------------------------

    def enum_to_idx(self, x: int) -> npt.NDArray:
        """Expand an enumerated index back into per-dimension bin indices (factored) (E -> I).

        Parameters
        ----------
        x : int
            A flat index in `[0, prod(self.n_bins))`.

        Returns
        -------
        npt.NDArray
            Bin indices reshaped to `space.shape`. Exact inverse of `idx_to_enum`.
        """
        idx = _unravel(x, self.n_bins)
        return idx.reshape(self.space.shape)

    def enum_to_value(self, x: int) -> npt.NDArray:
        """Map a enumeration index to its representative discretized (factored) sample (E -> V).

        Parameters
        ----------
        x : int
            A flat index in `[0, prod(self.n_bins))`.

        Returns
        -------
        npt.NDArray
            The representative bin-edge value, shape `space.shape`, float dtype.
        """
        return self.idx_to_value(self.enum_to_idx(x))

    def enum_to_orig(self, x: int) -> Point:
        """Map an enumerated index to a valid sample of `space` (E -> O).

        Parameters
        ----------
        x : int
            A flat index in `[0, prod(self.n_bins))`.

        Returns
        -------
        Point
            A representative sample satisfying `self.space.contains(...)`.
        """
        return self.value_to_orig(self.enum_to_value(x))

    def idx_to_value(self, x: npt.NDArray) -> npt.NDArray:
        """Map per-dimension bin indices to their bin-edge values (I -> V).

        Parameters
        ----------
        x : npt.NDArray
            Bin indices, shape `space.shape`.

        Returns
        -------
        npt.NDArray
            The lower edge of each indexed bin, shape `space.shape`, float dtype.
        """
        flat = np.atleast_1d(x).ravel()
        result = np.empty(flat.shape)
        for i, idx in enumerate(flat):
            result[i] = self[i][idx]
        return result.reshape(self.space.shape)

    def idx_to_orig(self, x: npt.NDArray) -> Point:
        """Map per-dimension bin indices to a valid sample of `space` (I -> O).

        Parameters
        ----------
        x : npt.NDArray
            Bin indices, shape `space.shape`.

        Returns
        -------
        Point
            A representative sample satisfying `self.space.contains(...)`.
        """
        return self.value_to_orig(self.idx_to_value(x))

    def value_to_orig(self, x: npt.NDArray) -> Point:
        """Cast a discretized value (factored) to the dtype and shape of `space` (V -> O).

        Parameters
        ----------
        x : npt.NDArray
            A snapped bin-edge value.

        Returns
        -------
        Point
            The same value as a valid sample of `space`.
        """
        value = np.atleast_1d(x)
        if isinstance(self.space, Discrete):
            return int(np.ceil(value.reshape(-1)[0]))
        if isinstance(self.space, MultiDiscrete):
            return np.ceil(value).astype(self.space.dtype).reshape(self.space.shape)
        return value.astype(self.space.dtype).reshape(self.space.shape)

    def idx_to_interval(self, x: npt.NDArray) -> Interval:
        """Map bin indices to the interval they could come from in the original space (I -> Interval).

        Parameters
        ----------
        x : npt.NDArray
            Bin indices, shape `space.shape`.

        Returns
        -------
        Interval
            Array of shape `(2, *space.shape)`; `[0]` holds the lower bound per
            dimension, `[1]` the upper. This is the canonical
            `BackwardKind.INTERVAL` payload.
        """
        flat = np.atleast_1d(x).ravel()
        lower = np.empty(flat.shape)
        upper = np.empty(flat.shape)
        for i, k in enumerate(flat):
            edges_i = self[i]
            lower[i] = edges_i[k]
            upper[i] = edges_i[k + 1]
        return np.stack([lower.reshape(self.space.shape), upper.reshape(self.space.shape)])

    def enum_to_interval(self, x: int) -> Interval:
        """Map abstract state (enum representation) to the interval they could come from in the original space (E -> Interval).

        Parameters
        ----------
        x : int
            The enumerated abstract state value, an integer number.

        Returns
        -------
        Interval
            Array of shape `(2, *space.shape)`; `[0]` holds the lower bound per
            dimension, `[1]` the upper. This is the canonical
            `BackwardKind.INTERVAL` payload.
        """
        return self.idx_to_interval(self.enum_to_idx(x))

    def value_to_interval(self, x: npt.NDArray) -> Interval:
        """Map the value representation of an abstract state to the interval they could come from in the original space (V -> Interval).

        Parameters
        ----------
        x : npt.NDArray
            Value representation of abstract state, shape `space.shape`.

        Returns
        -------
        Interval
            Array of shape `(2, *space.shape)`; `[0]` holds the lower bound per
            dimension, `[1]` the upper. This is the canonical
            `BackwardKind.INTERVAL` payload.
        """
        return self.idx_to_interval(self.value_to_idx(x))


# --- bin generation ----------------------------------------------------------


def _bounds_and_n_bins(
    space: Box, n_bins: int | npt.NDArray[np.integer[Any]]
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Get the bounds of `space` and the number of bins, one entry per dimension.

    Parameters
    ----------
    space : Box
        The space to be binned. `Discrete` and `MultiDiscrete` are also accepted.
    n_bins : int | array_like
        Bins per dimension. An int is used for every dimension; an array must have
        the same shape as `space`.

    Returns
    -------
    tuple[npt.NDArray, npt.NDArray, npt.NDArray]
        `(low, high, n_bins_per_dim)`, all of the same shape: `space.shape`, or
        `(1,)` for a `Discrete` space. `low` and `high` are the smallest and largest
        value of each dimension, both inclusive. `n_bins_per_dim` is `n_bins`
        expanded to one entry per dimension.

    Raises
    ------
    TypeError
        If `space` is not a `Box`, `Discrete` or `MultiDiscrete`.
    AssertionError
        If `n_bins` has the wrong shape or an entry smaller than 1.
    """
    if isinstance(space, Box):
        low = np.asarray(space.low)
        high = np.asarray(space.high)
    elif isinstance(space, Discrete):
        # Treat a scalar Discrete space as a single-dimension space so that the
        # returned BinEdges is nested (one BinEdge), consistent with Box spaces.
        low = np.array([space.start])
        high = np.array([space.start + space.n - 1])
    elif isinstance(space, MultiDiscrete):
        low = np.asarray(space.start)
        high = np.asarray(space.start + space.nvec - 1)
    else:
        raise TypeError(f"Unknown or unsupported type for gym.Space: {type(space) = }")

    if isinstance(n_bins, int):
        n_bins_per_dim = np.full(low.shape, n_bins, dtype=np.int64)
    else:
        n_bins_per_dim = np.asarray(n_bins)
    assert n_bins_per_dim.shape == low.shape, (
        "If n_bins is an array it must have the same shape as the space"
    )
    assert np.all(n_bins_per_dim >= 1), "Each dimension must have at least one bin"
    return low, high, n_bins_per_dim


def _assemble_bin_edges(space: Box, edges: list[BinEdge]) -> BinEdges:
    """Pack the bin edges of all dimensions into a single `BinEdges`.

    `BinEdges` stores all edges in one flat array, plus the `(start, end)` range of
    each dimension in it. E.g. the edges `[0, 1, 2]` and `[5, 6]` become
    `edges = [0, 1, 2, 5, 6]` and `ranges = [[0, 3], [3, 5]]`.

    Parameters
    ----------
    space : Box
        The space the edges belong to.
    edges : list[BinEdge]
        One ascending array of bin edges per flattened dimension of `space`. The
        arrays can have different lengths.

    Returns
    -------
    BinEdges
    """
    offsets = np.cumsum([0] + [len(edge) for edge in edges])
    ranges = np.lib.stride_tricks.sliding_window_view(offsets, 2)
    return BinEdges(space=space, edges=np.concatenate(edges), ranges=ranges)


def generate_box_bins(
    space: Box,
    bin_func: BinEdgeGenFunc,
    n_bins: int | npt.NDArray[np.integer[Any]],
) -> BinEdges:
    """Build a `BinEdges` for `space`, using `bin_func` per dimension.
    Use this function with custom `bin_func` parameter for custom binning.

    Parameters
    ----------
    space : Box
        The space to create the `BinEdges` for. `Discrete` and `MultiDiscrete`
        are also accepted and are treated as integer-valued ranges.
    bin_func : BinEdgeGenFunc
        A function `(start, end, n) -> NDArray` returning `n` bin boundaries sorted
        ascending, e.g. `np.linspace` or `centered_pow_bin`. It is called with
        `n_bins + 1` edges, since that many edges delimit `n_bins` bins.
    n_bins : int | array_like
        Bins per dimension. If an array, it must have the same shape as `space`.

    Returns
    -------
    BinEdges
        One `BinEdge` per flattened dimension of `space`, with `space` retained
        on the result. A scalar `Discrete` space is treated as a single-dimension
        space, so the result is always nested, consistent with vector `Box` spaces.

    Raises
    ------
    TypeError
        If `space` is not a `Box`, `Discrete` or `MultiDiscrete`.

    Notes
    -----
    The last bin per dimension is closed, `[e_{n-1}, high]`: `high` itself (and
    any value above it) is clamped into it, see `_orig_to_idx_njit`.
    """
    low, high, n_bins_per_dim = _bounds_and_n_bins(space, n_bins)

    edges = [
        bin_func(low_, high_, n_bins_ + 1)
        for low_, high_, n_bins_ in zip(
            low.ravel(), high.ravel(), n_bins_per_dim.ravel(), strict=True
        )
    ]
    return _assemble_bin_edges(space, edges)


def centered_pow_bin(
    start: float | int, end: float | int, n_samples: int, power: int = 2
) -> BinEdge:
    """Generate bin boundaries following a one-coefficient polynomial spacing.

    An input `x` is transformed as `x**power`. Samples are taken from the
    interval `[-1, 1]`, raised to `power` (sign-preserved for even powers),
    normalised, and then affinely mapped onto `[start, end]`. The result is
    denser near the centre of the interval than `np.linspace`.

    Parameters
    ----------
    start : float | int
        The lowest value of the bin array.
    end : float | int
        The highest value of the bin array.
    n_samples : int
        How many boundaries to include in the final array.
    power : int, default 2
        The power to raise each element by.

    Returns
    -------
    BinEdge
        A bin boundary array of `n_samples` values, sorted ascending.
    """
    b = np.linspace(-1, 1, n_samples)
    sign = np.sign(b)
    b = np.pow(b, power)
    if power % 2 == 0:
        b *= sign
    b /= b.max()
    b = (b + 1) / 2
    b *= end - start
    return b + start


def generate_quantile_bins(
    space: Box,
    dataset: list[list[tuple]],
    n_bins: int | npt.NDArray[np.integer[Any]],
    *,
    element: Literal["state", "action"],
) -> BinEdges:
    """Build a `BinEdges` for `space` whose bins hold equally many samples per dimension.

    This function is the data-driven counterpart of `generate_box_bins`: the inner bin edges are the quantiles of the samples in `dataset`, so densely visited regions get narrow bins. The outer edges are the bounds of `space`, so the bins still cover the whole space.
    
    May be used for state as well as action spaces, as indicated by the parameter `element`.

    Parameters
    ----------
    space : Box
        The space to create the `BinEdges` for. `Discrete` and `MultiDiscrete`
        are also accepted. Every dimension must be bounded.
    dataset : list[list[tuple]]
        List of trajectories, as returned by `VeriGymEnv.simulate()`. Each trajectory
        is a list of steps, and each step is a tuple
        `(state, action, reward, next_state, terminated)`.
        Only `state` or `action` is used, see `element`. Values outside of `space`
        are clipped to its bounds.
    n_bins : int | array_like
        Bins per dimension. If an array, it must have the same shape as `space`.
    element : {"state", "action"}, keyword-only
        Which element of each step to bin. Must match `space`: `"state"` for the
        observation space, `"action"` for the action space. Current implementation assumes the order 

    Returns
    -------
    BinEdges
        Can have fewer bins than `n_bins` in dimensions with many repeated values
        (see Notes); the actual number is `BinEdges.n_bins`.

    Raises
    ------
    TypeError
        If `space` is not a `Box`, `Discrete` or `MultiDiscrete`.
    ValueError
        If `space` is unbounded, if `element` is invalid, or if the samples do not
        have the shape of `space`, contain NaN, or are fewer than the bins of some
        dimension.

    Warns
    -----
    UserWarning
        If a dimension gets fewer bins than requested.

    Notes
    -----
    Each dimension is balanced on its own. The cells of the resulting grid (the
    abstract states) are in general *not* equally filled, e.g. if dimensions are
    correlated.

    Without repeated values, the bin counts of a dimension differ by at most one
    (if the samples have the dtype of `space`, otherwise up to rounding). Equal values always share
    a bin, so repeated values can make bins uneven. If one value is so frequent that
    several quantiles coincide, these are merged into one edge.

    Examples
    --------
    >>> space = Box(low=0.0, high=100.0, shape=(1,))
    >>> states = [[1.0], [2.0], [3.0], [4.0], [50.0], [90.0]]
    >>> trajectory = [(state, 0, 0.0, state, False) for state in states]
    >>> generate_quantile_bins(space, [trajectory], 2, element="state")[0].tolist()
    [0.0, 4.0, 100.0]
    """
    low, high, n_bins_per_dim = _bounds_and_n_bins(space, n_bins)
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError(
            "Quantile bins need a bounded space, but some bounds are infinite. "
            "Bound the space first, e.g. with `ReplaceInfObservation`."
        )

    if element not in ("state", "action"):
        raise ValueError(f'element must be "state" or "action", got {element!r}.')
    # step = (state, action, reward, next_state, terminated)
    position = 0 if element == "state" else 1
    samples = np.array(
        [step[position] for trajectory in dataset for step in trajectory],
        dtype=np.float64,
    )
    if len(samples) < n_bins_per_dim.max():
        raise ValueError(
            f"Cannot fill {n_bins_per_dim.max()} bins with only {len(samples)} samples."
        )
    if samples.shape[1:] != space.shape:
        raise ValueError(
            f"Each {element} in the dataset must have the shape of the space, "
            f"{space.shape}, got {samples.shape[1:]}."
        )
    if np.any(np.isnan(samples)):
        raise ValueError(f"The {element}s in the dataset must not contain NaN.")

    # One row per (flattened) dimension, holding the values of all samples in it.
    values_per_dim = samples.reshape(len(samples), -1).T
    edges = []
    for dim, (dim_values, low_, high_, n_bins_) in enumerate(
        zip(values_per_dim, low.ravel(), high.ravel(), n_bins_per_dim.ravel(), strict=True)
    ):
        # Edges must be representable in the space, otherwise the cast in
        # `value_to_orig` could move them into the neighbouring bin.
        dim_values = np.sort(np.clip(dim_values, low_, high_).astype(space.dtype))
        # Split the sorted values into `n_bins_` equally large groups. The first value
        # of each group becomes a bin edge. The first group is skipped, as its bin
        # starts at `low_`. E.g. 10 values in 3 bins: groups start at positions
        # 0, 3 and 6, so the values at positions 3 and 6 become edges.
        n_values = len(dim_values)
        group_numbers = np.arange(1, n_bins_)
        group_starts = group_numbers * n_values // n_bins_
        inner = dim_values[group_starts]
        # With repeated values, several groups can start with the same value.
        # Keep each edge only once.
        inner = np.unique(inner)
        # An edge at the smallest sample would leave the bin below it empty.
        inner = inner[inner > dim_values[0]]
        if isinstance(space, Box):
            inner = inner[inner < high_]
        else:
            # Between two integers, so that `high` can have a bin of its own.
            # `value_to_orig` rounds up again.
            inner = inner - 0.5

        if len(inner) + 1 < n_bins_:
            warnings.warn(
                f"Dimension {dim} gets {len(inner) + 1} instead of {n_bins_} bins, "
                "because of repeated values in the samples.",
                UserWarning,
                stacklevel=2,
            )
        edges.append(np.concatenate([[low_], inner, [high_]]))
    return _assemble_bin_edges(space, edges)


def nvec_from_samples(a: npt.NDArray):
    """Extract the `nvec` parameter for a `gymnasium.spaces.MultiDiscrete` space from a samples array.

    The function extracts all the unique observations for each dimension and creates an `nvec` from
    them.

    Parameters
    ----------
    a : npt.NDArray
        A numpy array containing observations from an environment or an MDP

    Returns
    -------
    npt.NDArray
        A vector that can be used to initialize

    Note
    ----
    The `nvec` only describes the amount of unique values in each dimension. It does
    not describe the bounds for these dimensions. Use `lookup_table_from_mdiscrete_samples` with
    the same input to retrieve a lookup table mapping the index in the `gym.spaces.MultiDiscrete` space
    to the actual values.
    """
    # TODO: Might be better in utils
    assert a.ndim > 1, (
        f"In order to generate an nvec, the array needs to have at least two dimension but has {a.ndim}"
    )
    nvec = np.zeros(a.shape[1:], dtype=int)
    for subview, subview_idx in subview_iter(a):
        unique_values = np.unique(subview)
        nvec[*subview_idx] = len(unique_values)
    return nvec


def subview_iter(
    a: npt.NDArray,
) -> Generator[tuple[npt.NDArray, tuple[int, ...]], None, None]:
    """
    Iterates over the subviews of an NDarray.

    This function generates subviews for all dimensions except the first
    (i.e., all but the batch dimension). Each yield returns a tuple containing
    the subview array and its corresponding index.

    Parameters
    ----------
    a : np.ndarray
        The input array to iterate over. Must have at least two dimensions.

    Yields
    ------
    tuple[npt.NDArray, tuple[int]]
        A tuple containing:
            - `subview`: ndarray, Subview of the input array for given indices.
            - `subview_idx`: tuple, Indices corresponding to the subview.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.array([[1, 2], [3, 4]])
    >>> list(subview_iter(a))
    [(array([1, 3]), (0,)), (array([2, 4]), (1,))]
    """
    shape_iter = [list(range(s_i)) for s_i in a.shape[1:]]
    for subview_idx in product(*shape_iter):
        yield a[:, *subview_idx], subview_idx


# --- validation --------------------------------------------------------------


def _check_compatible(space: Box, bin_edges: BinEdges) -> None:
    """Raise if `bin_edges` was not built for a space shaped like `space`.

    Parameters
    ----------
    space : Box
        The space whose samples are to be discretized.
    bin_edges : BinEdges
        The discretization structure to check against `space`.

    Raises
    ------
    ValueError
        If `space.shape != bin_edges.space.shape`, with both shapes in the message.
    """
    if space.shape != bin_edges.space.shape:
        raise ValueError(
            "The provided BinEdges are incompatible with the space "
            f"The provided space has shape: {space.shape} and the BinEdges "
            f"were create with a space of shape {bin_edges.space.shape}."
        )
