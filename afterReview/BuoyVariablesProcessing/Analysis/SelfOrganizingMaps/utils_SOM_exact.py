# ============================================================
# EXACT REPRODUCIBILITY (CPU-only, fixed seeds, 1 thread)
# Put this at the very top (before importing tensorflow)
# ============================================================
import os
SEED = 42

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"        # CPU only (key for exact reproducibility)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"        # avoid oneDNN kernel variability
os.environ["PYTHONHASHSEED"] = str(SEED)

import random
import numpy as np
import tensorflow as tf
import xarray as xr
from sklearn.preprocessing import StandardScaler

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

try:
    tf.config.experimental.enable_op_determinism(True)
except Exception:
    pass


class TFSelfOrganizingMap(tf.Module):
    """
    Toroidal (periodic) Self-Organizing Map with epoch-based training.
    CPU-only + stateless RNG + deterministic shuffling for exact reproducibility.
    """

    def __init__(self, m, n, seed: int = SEED, name=None):
        super().__init__(name=name)

        self.m = int(m)
        self.n = int(n)
        self.n_neurons = self.m * self.n

        self.seed = int(seed)

        # These will be initialized during training
        self.dim = None
        self.weights = None
        self.neuron_locations = None

        self.alpha_start = None
        self.sigma_start = None

        self._iteration = tf.Variable(0.0, trainable=False)
        self._n_iterations = None

        self.scaler = None
        self._bmu_coords = None

        # Deterministic NumPy RNG for shuffling
        self._rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------
    def _init_neurons(self, dim):
        """Initialize neuron grid and weights (deterministic)."""
        self.dim = int(dim)

        coords = [(i, j) for i in range(self.m) for j in range(self.n)]
        self.neuron_locations = tf.constant(coords, dtype=tf.float32)

        # Deterministic stateless init
        init = tf.random.stateless_normal(
            (self.n_neurons, self.dim),
            seed=(self.seed, 0),
            stddev=0.5,
            dtype=tf.float32,
        )
        self.weights = tf.Variable(init, trainable=False, name="som_weights")

    @tf.function
    def _decay(self):
        frac = self._iteration / self._n_iterations
        alpha_t = self.alpha_start * tf.exp(-frac)
        sigma_t = self.sigma_start * tf.exp(-frac)
        return alpha_t, sigma_t

    @tf.function
    def _find_bmu_indices(self, x_batch):
        x_exp = tf.expand_dims(x_batch, axis=1)
        w_exp = tf.expand_dims(self.weights, axis=0)
        dist_sq = tf.reduce_sum(tf.square(x_exp - w_exp), axis=2)
        return tf.argmin(dist_sq, axis=1, output_type=tf.int32)

    @tf.function
    def _train_step(self, x_batch):
        bmu_idx = self._find_bmu_indices(x_batch)
        alpha_t, sigma_t = self._decay()

        bmu_locs = tf.gather(self.neuron_locations, bmu_idx)
        neuron_locs = tf.expand_dims(self.neuron_locations, axis=0)
        bmu_locs = tf.expand_dims(bmu_locs, axis=1)

        m = tf.cast(self.m, tf.float32)
        n = tf.cast(self.n, tf.float32)

        dx = tf.abs(neuron_locs[..., 0] - bmu_locs[..., 0])
        dy = tf.abs(neuron_locs[..., 1] - bmu_locs[..., 1])

        dx = tf.minimum(dx, m - dx)
        dy = tf.minimum(dy, n - dy)

        grid_dist_sq = dx * dx + dy * dy

        sigma_sq = tf.square(sigma_t) + 1e-8
        h = tf.exp(-grid_dist_sq / (2.0 * sigma_sq))

        x_exp = tf.expand_dims(x_batch, axis=1)
        w_exp = tf.expand_dims(self.weights, axis=0)

        diff = x_exp - w_exp
        h = tf.expand_dims(h, axis=2)

        delta_w = alpha_t * tf.reduce_mean(h * diff, axis=0)
        self.weights.assign_add(delta_w)
        self._iteration.assign_add(1.0)

    # ------------------------------------------------------------
    # Public training interface
    # ------------------------------------------------------------
    def train(
        self,
        X,
        *,
        alpha_start=0.5,
        sigma_start=None,
        batch_size=128,
        n_epochs=20,
        n_iterations=None,
        standardize=True,
        verbose=True,
        seed: int | None = None,  # optional: override deterministic shuffle seed per train call
        reinit: bool = False,      # if True, reinitialize weights even if already trained
    ):
        """
        Train the SOM deterministically.
        """
        X = np.asarray(X)
        N, dim = X.shape

        # Allow deterministic override per train() call
        if seed is not None:
            self.seed = int(seed)
            self._rng = np.random.default_rng(self.seed)

        if reinit or (self.weights is None):
            self._init_neurons(dim)

        if standardize:
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X)

        X = X.astype("float32")

        self.alpha_start = tf.constant(alpha_start, tf.float32)
        if sigma_start is None:
            sigma_start = max(self.m, self.n) / 2.0
        self.sigma_start = tf.constant(float(sigma_start), tf.float32)

        steps_per_epoch = int(np.ceil(N / batch_size))
        total_steps = n_epochs * steps_per_epoch
        if n_iterations is None:
            n_iterations = total_steps

        self._n_iterations = tf.constant(float(n_iterations), tf.float32)
        self._iteration.assign(0.0)

        if verbose:
            print(f"SOM grid      : {self.m} x {self.n}")
            print(f"Data size     : {N}")
            print(f"Feature dim   : {dim}")
            print(f"Epochs        : {n_epochs}")
            print(f"Batch size    : {batch_size}")
            print(f"Decay steps   : {n_iterations}")
            print(f"Seed          : {self.seed}")
            print("")

        for epoch in range(n_epochs):
            perm = self._rng.permutation(N)  # deterministic shuffle
            Xs = X[perm]

            for k in range(steps_per_epoch):
                start = k * batch_size
                end = min((k + 1) * batch_size, N)
                self._train_step(Xs[start:end])

            if verbose:
                print(f"Epoch {epoch+1}/{n_epochs} completed")

    # ------------------------------------------------------------
    # Analysis utilities
    # ------------------------------------------------------------
    @tf.function
    def map_bmu(self, x_batch):
        bmu_idx = self._find_bmu_indices(x_batch)
        return tf.gather(self.neuron_locations, bmu_idx)

    def map_bmu_large(self, X, batch_size=1024):
        if self.scaler is not None:
            X = self.scaler.transform(X)

        X = np.asarray(X, dtype="float32")
        coords = []
        for i in range(0, X.shape[0], batch_size):
            coords.append(self.map_bmu(X[i:i+batch_size]).numpy())

        self._bmu_coords = np.vstack(coords)
        return self._bmu_coords

    def get_weights_grid(self):
        return self.weights.numpy().reshape(self.m, self.n, self.dim)

    def get_u_matrix(self):
        W = self.get_weights_grid()
        umap = np.zeros((self.m, self.n), dtype=float)

        for i in range(self.m):
            for j in range(self.n):
                neigh = []
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.m and 0 <= nj < self.n:
                        neigh.append(W[ni, nj])
                if neigh:
                    umap[i, j] = np.mean(
                        np.linalg.norm(np.asarray(neigh) - W[i, j], axis=1)
                    )
        return umap

    def get_hit_map(self):
        if self._bmu_coords is None:
            raise RuntimeError("Call map_bmu_large(X) first.")

        flat = (
            self._bmu_coords[:, 0].astype(int) * self.n
            + self._bmu_coords[:, 1].astype(int)
        )
        counts = np.bincount(flat, minlength=self.m * self.n)
        return counts.reshape(self.m, self.n)


# ============================================================
# DATASET / LABELING FUNCTIONS
# ============================================================

def add_som_bmu_indices_from_som_to_dataset(
    ds: xr.Dataset,
    som: TFSelfOrganizingMap,
    feature_vars,
    dim_name: str = "count",
    batch_size: int = 1024,
) -> xr.Dataset:
    """
    Add SOM BMU indices (som_i, som_j, som_id) to an xarray Dataset.
    If BMU coordinates are not yet stored in the SOM, they are computed.
    """
    if not hasattr(som, "_bmu_coords") or som._bmu_coords is None:
        try:
            X = np.stack([ds[var].values for var in feature_vars], axis=1)
        except KeyError as e:
            raise KeyError(f"One or more feature variables not found in Dataset: {e}")

        som.map_bmu_large(X, batch_size=batch_size)

    bmu_coords = som._bmu_coords

    if dim_name not in ds.dims:
        raise ValueError(f"Dimension '{dim_name}' not found in Dataset dims: {list(ds.dims)}")

    N = ds.sizes[dim_name]
    if bmu_coords.shape[0] != N:
        raise ValueError(
            f"Length mismatch: SOM has {bmu_coords.shape[0]} BMUs, "
            f"but ds has size {N} along dimension '{dim_name}'."
        )

    m, n = som.m, som.n
    som_i = bmu_coords[:, 0].astype(int)
    som_j = bmu_coords[:, 1].astype(int)
    som_id = som_i * n + som_j

    som_i_da = xr.DataArray(som_i, dims=(dim_name,), coords={dim_name: ds[dim_name]}, name="som_i")
    som_j_da = xr.DataArray(som_j, dims=(dim_name,), coords={dim_name: ds[dim_name]}, name="som_j")
    som_id_da = xr.DataArray(som_id, dims=(dim_name,), coords={dim_name: ds[dim_name]}, name="som_id")

    return ds.assign(som_i=som_i_da, som_j=som_j_da).assign_coords(som_id=som_id_da)


def som_bmu_mean_2d(
    ds: xr.Dataset,
    som: TFSelfOrganizingMap,
    feature_name: str,
    dim_name: str = "count",
) -> np.ndarray:
    """
    Compute the mean of a feature on each SOM BMU and return a 2D map.
    """
    if feature_name not in ds.data_vars:
        raise KeyError(f"Feature '{feature_name}' not found in Dataset data_vars.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset dims.")

    has_som_id_var = "som_id" in ds.data_vars
    has_som_id_coord = "som_id" in ds.coords
    if not (has_som_id_var or has_som_id_coord):
        raise KeyError("Dataset must contain 'som_id' as a data variable or coordinate.")

    m, n = som.m, som.n
    n_neurons = m * n

    mean_by_som_id = ds[feature_name].groupby("som_id").mean(dim_name)

    mean_flat = np.full(n_neurons, np.nan, dtype=float)
    som_id_vals = mean_by_som_id["som_id"].values.astype(int)
    mean_flat[som_id_vals] = mean_by_som_id.values

    return mean_flat.reshape(m, n)


def add_som_umatrix_label_by_threshold(
    ds: xr.Dataset,
    som: TFSelfOrganizingMap,
    threshold: float,
    dim_name: str = "count",
    label_name: str = "som_label",
) -> xr.Dataset:
    """
    Label each sample (0/1) based on a threshold applied to U-matrix at its BMU:
        1 if U(BMU) >= threshold else 0
    """
    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j' variables.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset.")

    u_matrix = som.get_u_matrix()
    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)
    u_values = u_matrix[som_i, som_j]

    labels = (u_values >= float(threshold)).astype(np.int32)

    return ds.assign({
        label_name: xr.DataArray(labels, dims=(dim_name,), coords={dim_name: ds[dim_name]}, name=label_name)
    })


def add_som_umatrix_label_percentile(
    ds: xr.Dataset,
    som: TFSelfOrganizingMap,
    top_percent: float = 20.0,
    dim_name: str = "count",
    label_name: str = "som_label",
    ignore_nan: bool = True,
) -> xr.Dataset:
    """
    Label each sample (0/1) using an automatic percentile threshold on U-matrix:
        thr = percentile(U, 100-top_percent)
        1 if U(BMU) >= thr else 0
    """
    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j' variables.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset.")
    if not (0.0 < float(top_percent) < 100.0):
        raise ValueError("top_percent must be in (0, 100).")

    u_matrix = som.get_u_matrix()
    q = 100.0 - float(top_percent)

    thr = float(np.nanpercentile(u_matrix, q) if ignore_nan else np.percentile(u_matrix, q))

    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)
    u_values = u_matrix[som_i, som_j]

    labels = (u_values >= thr).astype(np.int32)

    label_da = xr.DataArray(
        labels,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name=label_name,
        attrs={
            "som_u_matrix_threshold": thr,
            "som_u_matrix_top_percent": float(top_percent),
            "som_u_matrix_quantile_used": q,
            "som_u_matrix_label_rule": "1 if U(BMU) >= threshold else 0",
        },
    )
    return ds.assign({label_name: label_da})


def add_som_closed_contour_region_labels_percentile_periodic(
    ds: xr.Dataset,
    som: TFSelfOrganizingMap,
    percentile: float = 30.0,    # e.g. bottom 30% of U-matrix
    *,
    dim_name: str = "count",
    label_name: str = "som_region",
    connectivity: int = 4,       # 4 or 8
    sort_by: str = "size_desc",  # "size_desc" or "none"
    add_grid_var: bool = False,
    grid_var_name: str = "som_region_grid",
    ignore_nan: bool = True,
    wrap_x: bool = True,
    wrap_y: bool = True,
) -> xr.Dataset:
    """
    Periodic (toroidal) connected-component labeling on the SOM U-matrix using a percentile threshold.

    threshold = percentile(U, percentile)
    mask(i,j) = U(i,j) < threshold

    On a periodic domain there is no boundary, so we label ALL connected components of the mask.
    Components are optionally sorted by size so the largest region gets label 1.
    Samples inherit the region label of their BMU.
    """
    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j'.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if not (0 < float(percentile) < 100):
        raise ValueError("percentile must be between 0 and 100.")

    u = som.get_u_matrix()
    m, n = u.shape

    thr = float(np.nanpercentile(u, float(percentile)) if ignore_nan else np.percentile(u, float(percentile)))
    mask = (u < thr)

    if connectivity == 4:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1)]
    else:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1),
                (-1,-1),(-1,1),(1,-1),(1,1)]

    visited = np.zeros((m, n), dtype=bool)
    components = []

    def step_idx(ii, jj):
        if wrap_x:
            ii = ii % m
        if wrap_y:
            jj = jj % n
        if 0 <= ii < m and 0 <= jj < n:
            return ii, jj
        return None

    for i0 in range(m):
        for j0 in range(n):
            if not mask[i0, j0] or visited[i0, j0]:
                continue

            stack = [(i0, j0)]
            visited[i0, j0] = True
            cells = []

            while stack:
                i, j = stack.pop()
                cells.append((i, j))

                for di, dj in nbrs:
                    nxt = step_idx(i + di, j + dj)
                    if nxt is None:
                        continue
                    ii, jj = nxt
                    if mask[ii, jj] and not visited[ii, jj]:
                        visited[ii, jj] = True
                        stack.append((ii, jj))

            components.append(cells)

    if sort_by == "size_desc":
        components.sort(key=len, reverse=True)
    elif sort_by != "none":
        raise ValueError("sort_by must be 'size_desc' or 'none'.")

    label_grid = np.zeros((m, n), dtype=np.int32)
    for k, cells in enumerate(components, start=1):
        for (i, j) in cells:
            label_grid[i, j] = k

    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)
    sample_labels = label_grid[som_i, som_j].astype(np.int32)

    label_da = xr.DataArray(
        sample_labels,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name=label_name,
        attrs={
            "som_u_matrix_percentile": float(percentile),
            "som_u_matrix_threshold_value": float(thr),
            "region_definition": "connected components of U < percentile(U) on periodic grid",
            "connectivity": int(connectivity),
            "n_regions": int(len(components)),
            "wrap_x": int(wrap_x),
            "wrap_y": int(wrap_y),
            "label_0_meaning": "BMU not in U<threshold mask",
        },
    )

    ds_out = ds.assign({label_name: label_da})

    if add_grid_var:
        ds_out[grid_var_name] = xr.DataArray(
            label_grid,
            dims=("som_m", "som_n"),
            coords={"som_m": np.arange(m), "som_n": np.arange(n)},
            attrs={
                "description": "Region labels on periodic SOM U-matrix (U<threshold), 0=outside mask",
                "som_u_matrix_percentile": float(percentile),
                "som_u_matrix_threshold_value": float(thr),
                "connectivity": int(connectivity),
                "wrap_x": int(wrap_x),
                "wrap_y": int(wrap_y),
            },
        )

    return ds_out
