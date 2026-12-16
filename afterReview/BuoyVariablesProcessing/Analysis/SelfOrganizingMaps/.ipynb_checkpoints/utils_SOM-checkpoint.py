import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
import numpy as np
import xarray as xr
from sklearn.preprocessing import StandardScaler

physical_devices = tf.config.list_physical_devices('GPU')

if physical_devices:
    try:
        # Enable memory growth on all visible GPUs
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print("Memory growth enabled for all physical GPUs.")
    except RuntimeError as e:
        # Must be set before GPUs have been initialized
        print(e)

class TFSelfOrganizingMap(tf.Module):
    """
    Toroidal (periodic) Self-Organizing Map with epoch-based training.
    """

    def __init__(self, m, n, name=None):
        """
        Parameters
        ----------
        m, n : int
            SOM grid size (m x n).
        """
        super().__init__(name=name)

        self.m = m
        self.n = n
        self.n_neurons = m * n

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

    # ------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------
    def _init_neurons(self, dim):
        """Initialize neuron grid and weights."""
        self.dim = dim

        # Grid coordinates (i, j)
        coords = [(i, j) for i in range(self.m) for j in range(self.n)]
        self.neuron_locations = tf.constant(coords, dtype=tf.float32)

        # Weights
        init = tf.random.normal((self.n_neurons, dim), stddev=0.5)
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
    ):
        """
        Train the SOM.

        Parameters
        ----------
        X : np.ndarray, shape (N, dim)
        alpha_start : float
            Initial learning rate.
        sigma_start : float or None
            Initial neighborhood radius (grid units).
            If None, defaults to max(m, n) / 2.
        batch_size : int
        n_epochs : int
        n_iterations : int or None
            Total decay steps. If None, uses n_epochs * ceil(N / batch_size).
        standardize : bool
            Whether to standardize features.
        """
        X = np.asarray(X)
        N, dim = X.shape

        # Initialize SOM internals if needed
        if self.weights is None:
            self._init_neurons(dim)

        if standardize:
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X)

        X = X.astype("float32")

        self.alpha_start = tf.constant(alpha_start, tf.float32)
        if sigma_start is None:
            sigma_start = max(self.m, self.n) / 2.0
        self.sigma_start = tf.constant(sigma_start, tf.float32)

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
            print("")

        for epoch in range(n_epochs):
            perm = np.random.permutation(N)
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

        X = X.astype("float32")
        coords = []

        for i in range(0, X.shape[0], batch_size):
            coords.append(self.map_bmu(X[i:i+batch_size]).numpy())

        self._bmu_coords = np.vstack(coords)
        return self._bmu_coords

    def get_weights_grid(self):
        return self.weights.numpy().reshape(self.m, self.n, self.dim)

    def get_u_matrix(self):
        W = self.get_weights_grid()
        umap = np.zeros((self.m, self.n))

        for i in range(self.m):
            for j in range(self.n):
                neigh = []
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < self.m and 0 <= nj < self.n:
                        neigh.append(W[ni, nj])
                if neigh:
                    umap[i, j] = np.mean(
                        np.linalg.norm(np.array(neigh) - W[i, j], axis=1)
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



def add_som_bmu_indices_from_som_to_dataset(
    ds: xr.Dataset,
    som,
    feature_vars,
    dim_name: str = "count",
    batch_size: int = 1024,
) -> xr.Dataset:
    """
    Add SOM BMU indices (som_i, som_j, som_id) to an xarray Dataset.
    If BMU coordinates are not yet stored in the SOM, they are computed.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing the features used for SOM mapping.
    som : TFSelfOrganizingMap
        Trained SOM object.
    feature_vars : list of str
        Variable names in ds used to build the feature matrix X
        (must be the SAME variables used during SOM training).
    dim_name : str, default "count"
        Sample dimension name.
    batch_size : int
        Batch size used if BMUs need to be computed.

    Returns
    -------
    ds_out : xarray.Dataset
        Dataset with added variables:
          - som_i (dim_name)
          - som_j (dim_name)
          - som_id (dim_name)
    """
        
    # ------------------------------------------------------------
    # 1) Ensure BMU coordinates exist
    # ------------------------------------------------------------
    if not hasattr(som, "_bmu_coords") or som._bmu_coords is None:

        # Build feature matrix X from Dataset
        try:
            X = np.stack(
                [ds[var].values for var in feature_vars],
                axis=1,
            )
        except KeyError as e:
            raise KeyError(
                f"One or more feature variables not found in Dataset: {e}"
            )

        # Compute and store BMUs
        som.map_bmu_large(X, batch_size=batch_size)

    bmu_coords = som._bmu_coords  # now guaranteed to exist

    # ------------------------------------------------------------
    # 2) Sanity checks
    # ------------------------------------------------------------
    if dim_name not in ds.dims:
        raise ValueError(
            f"Dimension '{dim_name}' not found in Dataset dims: {list(ds.dims)}"
        )

    N = ds.sizes[dim_name]
    if bmu_coords.shape[0] != N:
        raise ValueError(
            f"Length mismatch: SOM has {bmu_coords.shape[0]} BMUs, "
            f"but ds has size {N} along dimension '{dim_name}'."
        )

    m, n = som.m, som.n

    # ------------------------------------------------------------
    # 3) Flatten BMU coordinates
    # ------------------------------------------------------------
    som_i = bmu_coords[:, 0].astype(int)
    som_j = bmu_coords[:, 1].astype(int)
    som_id = som_i * n + som_j

    # ------------------------------------------------------------
    # 4) Build DataArrays
    # ------------------------------------------------------------
    som_i_da = xr.DataArray(
        som_i,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name="som_i",
    )

    som_j_da = xr.DataArray(
        som_j,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name="som_j",
    )

    som_id_da = xr.DataArray(
        som_id,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name="som_id",
    )

    # ------------------------------------------------------------
    # 5) Return new Dataset with SOM indices attached
    # ------------------------------------------------------------
    ds_out = ds.assign(
        som_i=som_i_da,
        som_j=som_j_da,
    ).assign_coords(
        som_id=som_id_da,
    )

    return ds_out


def som_bmu_mean_2d(
    ds: xr.Dataset,
    som,
    feature_name: str,
    dim_name: str = "count",
) -> np.ndarray:
    """
    Compute the mean of a feature on each SOM BMU and return a 2D map.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing:
          - feature_name
          - variable or coordinate 'som_id' defined along dim_name
    som : TFSelfOrganizingMap
        Trained SOM object (used for m, n).
    feature_name : str
        Name of the variable in ds to average.
    dim_name : str, default "count"
        Sample dimension name used for averaging.

    Returns
    -------
    mean_2d : np.ndarray, shape (m, n)
        Mean value of feature_name on each BMU.
        BMUs with no samples are NaN.
    """

    # --- sanity checks for feature and dimension ---
    if feature_name not in ds.data_vars:
        raise KeyError(f"Feature '{feature_name}' not found in Dataset data_vars.")

    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset dims.")

    # Accept som_id as either a data_var or a coord
    has_som_id_var = "som_id" in ds.data_vars
    has_som_id_coord = "som_id" in ds.coords

    if not (has_som_id_var or has_som_id_coord):
        raise KeyError(
            "Dataset must contain 'som_id' as a data variable or coordinate."
        )

    m, n = som.m, som.n
    n_neurons = m * n

    # --- group by som_id and compute mean ---
    # xarray will look up 'som_id' in coords or data_vars as needed
    mean_by_som_id = ds[feature_name].groupby("som_id").mean(dim_name)

    # --- fill full grid (flattened) ---
    mean_flat = np.full(n_neurons, np.nan, dtype=float)

    som_id_vals = mean_by_som_id["som_id"].values.astype(int)
    mean_vals = mean_by_som_id.values

    mean_flat[som_id_vals] = mean_vals

    # --- reshape to (m, n) ---
    mean_2d = mean_flat.reshape(m, n)

    return mean_2d

def add_som_umatrix_label_percentile(
    ds: xr.Dataset,
    som,
    top_percent: float = 20.0,
    dim_name: str = "count",
    label_name: str = "som_label",
    ignore_nan: bool = True,
):
    """
    Label each sample (0/1) based on an automatic percentile threshold applied to
    U-matrix values at the sample's BMU.

    By default, labels the top 20% highest U-matrix BMU values as 1 (often "boundaries"),
    and the rest as 0.

    Label rule:
        1  if U_matrix(BMU) >= percentile(U_matrix, 100 - top_percent)
        0  otherwise

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset that already contains som_i and som_j.
    som : TFSelfOrganizingMap
        Trained SOM object.
    top_percent : float, default 20.0
        Percent of highest U-matrix values to label as 1. Must be in (0, 100).
        Example: 20 => top 20% highest U values are 1.
    dim_name : str, default "count"
        Sample dimension.
    label_name : str, default "som_label"
        Output label variable name.
    ignore_nan : bool, default True
        If True, compute percentile with np.nanpercentile (recommended).

    Returns
    -------
    ds_out : xarray.Dataset
        Dataset with:
          - label_name: (dim_name,) int {0,1}
        and an attribute storing the chosen threshold.
    """

    # ---- checks ----
    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j' variables.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset.")
    if not (0.0 < float(top_percent) < 100.0):
        raise ValueError("top_percent must be in (0, 100).")

    # ---- U-matrix + percentile threshold ----
    u_matrix = som.get_u_matrix()
    q = 100.0 - float(top_percent)  # e.g., top 20% => 80th percentile threshold

    if ignore_nan:
        thr = float(np.nanpercentile(u_matrix, q))
    else:
        thr = float(np.percentile(u_matrix, q))

    # ---- per-sample U value at BMU ----
    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)
    u_values = u_matrix[som_i, som_j]

    # ---- labels: top-percent highest U-values as 1 ----
    labels = (u_values >= thr).astype(int)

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


def add_som_umatrix_label_by_threshold(
    ds: xr.Dataset,
    som,
    threshold: float,
    dim_name: str = "count",
    label_name: str = "som_label",
) -> xr.Dataset:
    """
    Label each sample (0/1) based on a threshold applied to the SOM U-matrix.

    A sample receives:
        1  if U_matrix value at its BMU >= threshold
        0  otherwise

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset that already contains som_i and som_j (or som_id).
    som : TFSelfOrganizingMap
        Trained SOM object.
    threshold : float
        Threshold applied to U-matrix values.
    dim_name : str, default "count"
        Sample dimension.
    label_name : str, default "som_label"
        Name of the output label variable.

    Returns
    -------
    ds_out : xr.Dataset
        Dataset with added binary label variable.
    """

    # ------------------------------------------------------------
    # 1) Ensure required SOM indices exist
    # ------------------------------------------------------------
    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j' variables.")

    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset.")

    # ------------------------------------------------------------
    # 2) Compute U-matrix
    # ------------------------------------------------------------
    u_matrix = som.get_u_matrix()

    # ------------------------------------------------------------
    # 3) Extract U-matrix value at each sample's BMU
    # ------------------------------------------------------------
    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)

    u_values = u_matrix[som_i, som_j]

    # ------------------------------------------------------------
    # 4) Apply threshold to create binary labels
    # ------------------------------------------------------------
    labels = (u_values >= threshold).astype(int)

    label_da = xr.DataArray(
        labels,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name=label_name,
    )

    # ------------------------------------------------------------
    # 5) Return dataset with labels added
    # ------------------------------------------------------------
    ds_out = ds.assign({label_name: label_da})

    return ds_out


def add_som_closed_contour_region_labels(
    ds: xr.Dataset,
    som,
    threshold: float,
    *,
    dim_name: str = "count",
    label_name: str = "som_region",
    connectivity: int = 4,
    sort_by: str = "size_desc",   # "size_desc" or "none"
    add_grid_var: bool = False,   # optionally attach 2D label grid to ds
    grid_var_name: str = "som_region_grid",
) -> xr.Dataset:
    """
    Label samples by *closed* threshold-contour regions on the SOM U-matrix.

    We define regions as connected components of the mask:
        mask(i,j) = (U(i,j) < threshold)

    Only components that do NOT touch the domain boundary are considered "closed contours".
    Each closed component gets an integer label: 1, 2, 3, ...
    Samples inherit the label of their BMU cell. Samples whose BMU is not inside any closed
    region get label 0.

    Notes
    -----
    - This treats the U-matrix grid as a standard 2D image (no periodic wrap for labeling).
    - Connectivity: 4 (von Neumann) or 8 (Moore).

    Requirements
    ------------
    ds must already have variables 'som_i' and 'som_j' along dim_name.

    Returns
    -------
    ds_out : xr.Dataset
        Dataset with added variable `label_name` (dim_name,) int.
        Optionally adds 2D `grid_var_name` (m,n) int if add_grid_var=True.
    """
    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j' variables.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found in Dataset.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")

    u = som.get_u_matrix()
    m, n = u.shape
    mask = (u < threshold)

    # neighbor offsets
    if connectivity == 4:
        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1)]

    visited = np.zeros((m, n), dtype=bool)
    components = []  # list of dicts: {"cells": [(i,j),...], "touches_boundary": bool}

    # ---- find connected components in mask ----
    for i0 in range(m):
        for j0 in range(n):
            if not mask[i0, j0] or visited[i0, j0]:
                continue

            stack = [(i0, j0)]
            visited[i0, j0] = True
            cells = []
            touches = False

            while stack:
                i, j = stack.pop()
                cells.append((i, j))

                if i == 0 or i == m - 1 or j == 0 or j == n - 1:
                    touches = True

                for di, dj in nbrs:
                    ii, jj = i + di, j + dj
                    if 0 <= ii < m and 0 <= jj < n:
                        if mask[ii, jj] and not visited[ii, jj]:
                            visited[ii, jj] = True
                            stack.append((ii, jj))

            components.append({"cells": cells, "touches_boundary": touches})

    # ---- keep only closed components (do not touch boundary) ----
    closed = [c for c in components if not c["touches_boundary"]]

    # ---- optional ordering: largest region gets label 1 ----
    if sort_by == "size_desc":
        closed.sort(key=lambda c: len(c["cells"]), reverse=True)
    elif sort_by != "none":
        raise ValueError("sort_by must be 'size_desc' or 'none'.")

    # ---- build label grid (m,n) ----
    label_grid = np.zeros((m, n), dtype=np.int32)
    for k, comp in enumerate(closed, start=1):
        for (i, j) in comp["cells"]:
            label_grid[i, j] = k

    # ---- map each sample via its BMU (som_i, som_j) ----
    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)
    sample_labels = label_grid[som_i, som_j].astype(np.int32)

    label_da = xr.DataArray(
        sample_labels,
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name=label_name,
        attrs={
            "som_u_matrix_threshold": float(threshold),
            "som_region_definition": "connected components of U<threshold that do not touch boundary",
            "connectivity": int(connectivity),
            "n_closed_regions": int(len(closed)),
            "label_0_meaning": "not in any closed region",
        },
    )

    ds_out = ds.assign({label_name: label_da})

    if add_grid_var:
        ds_out[grid_var_name] = xr.DataArray(
            label_grid,
            dims=("som_m", "som_n"),
            coords={"som_m": np.arange(m), "som_n": np.arange(n)},
            attrs={
                "description": "Closed-contour region labels on SOM U-matrix (U<threshold), 0=not closed/none",
                "som_u_matrix_threshold": float(threshold),
                "connectivity": int(connectivity),
            },
        )

    return ds_out

def add_som_closed_contour_region_labels_percentile(
    ds: xr.Dataset,
    som,
    percentile: float = 30.0,   # e.g. bottom 30% of U-matrix
    *,
    dim_name: str = "count",
    label_name: str = "som_region",
    connectivity: int = 4,
    sort_by: str = "size_desc",
    add_grid_var: bool = False,
    grid_var_name: str = "som_region_grid",
    ignore_nan: bool = True,
) -> xr.Dataset:
    """
    Label samples by closed contour regions defined using a percentile
    of the SOM U-matrix.

    Regions are connected components of:
        mask(i,j) = (U(i,j) < percentile(U, percentile))

    Only components that do NOT touch the domain boundary are kept.
    Each closed component gets labels 1,2,3,...

    percentile example:
        30 → bottom 30% of U-matrix values

    Returns
    -------
    xr.Dataset with added region labels.
    """

    if "som_i" not in ds or "som_j" not in ds:
        raise KeyError("Dataset must contain 'som_i' and 'som_j'.")
    if dim_name not in ds.dims:
        raise KeyError(f"Dimension '{dim_name}' not found.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if not (0 < percentile < 100):
        raise ValueError("percentile must be between 0 and 100.")

    # ------------------------------------------------------------
    # Compute percentile-based threshold
    # ------------------------------------------------------------
    u = som.get_u_matrix()

    if ignore_nan:
        threshold = float(np.nanpercentile(u, percentile))
    else:
        threshold = float(np.percentile(u, percentile))

    m, n = u.shape
    mask = (u < threshold)

    # ------------------------------------------------------------
    # Neighbor definition
    # ------------------------------------------------------------
    if connectivity == 4:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1)]
    else:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1),
                (-1,-1),(-1,1),(1,-1),(1,1)]

    visited = np.zeros((m,n), dtype=bool)
    components = []

    # ------------------------------------------------------------
    # Connected component detection
    # ------------------------------------------------------------
    for i0 in range(m):
        for j0 in range(n):
            if not mask[i0,j0] or visited[i0,j0]:
                continue

            stack = [(i0,j0)]
            visited[i0,j0] = True
            cells = []
            touches_boundary = False

            while stack:
                i,j = stack.pop()
                cells.append((i,j))

                if i==0 or i==m-1 or j==0 or j==n-1:
                    touches_boundary = True

                for di,dj in nbrs:
                    ii, jj = i+di, j+dj
                    if 0<=ii<m and 0<=jj<n:
                        if mask[ii,jj] and not visited[ii,jj]:
                            visited[ii,jj] = True
                            stack.append((ii,jj))

            components.append(
                {"cells":cells, "touches_boundary":touches_boundary}
            )

    # ------------------------------------------------------------
    # Keep only closed contours
    # ------------------------------------------------------------
    closed = [c for c in components if not c["touches_boundary"]]

    if sort_by == "size_desc":
        closed.sort(key=lambda c: len(c["cells"]), reverse=True)
    elif sort_by != "none":
        raise ValueError("sort_by must be 'size_desc' or 'none'.")

    # ------------------------------------------------------------
    # Build label grid
    # ------------------------------------------------------------
    label_grid = np.zeros((m,n), dtype=np.int32)
    for k, comp in enumerate(closed, start=1):
        for (i,j) in comp["cells"]:
            label_grid[i,j] = k

    # ------------------------------------------------------------
    # Map labels to samples
    # ------------------------------------------------------------
    som_i = ds["som_i"].values.astype(int)
    som_j = ds["som_j"].values.astype(int)
    sample_labels = label_grid[som_i, som_j]

    label_da = xr.DataArray(
        sample_labels.astype(np.int32),
        dims=(dim_name,),
        coords={dim_name: ds[dim_name]},
        name=label_name,
        attrs={
            "som_u_matrix_percentile": float(percentile),
            "som_u_matrix_threshold_value": float(threshold),
            "region_definition": "connected components of U < percentile(U)",
            "connectivity": connectivity,
            "n_closed_regions": len(closed),
            "label_0_meaning": "not in closed contour region",
        },
    )

    ds_out = ds.assign({label_name: label_da})

    if add_grid_var:
        ds_out[grid_var_name] = xr.DataArray(
            label_grid,
            dims=("som_m","som_n"),
            coords={"som_m": np.arange(m),
                    "som_n": np.arange(n)},
        )

    return ds_out

def add_som_closed_contour_region_labels_percentile_periodic(
    ds: xr.Dataset,
    som,
    percentile: float = 30.0,   # e.g. bottom 30% of U-matrix
    *,
    dim_name: str = "count",
    label_name: str = "som_region",
    connectivity: int = 4,      # 4 (von Neumann) or 8 (Moore)
    sort_by: str = "size_desc", # "size_desc" or "none"
    add_grid_var: bool = False,
    grid_var_name: str = "som_region_grid",
    ignore_nan: bool = True,
    wrap_x: bool = True,        # periodic in i (0..m-1)
    wrap_y: bool = True,        # periodic in j (0..n-1)
) -> xr.Dataset:
    """
    Periodic (toroidal) version: connected components are computed with wrap-around
    neighbors in x and/or y.

    Regions are connected components of:
        mask(i,j) = (U(i,j) < percentile(U, percentile))

    Labels:
      - Each connected component gets 1,2,3,... (optionally sorted by size).
      - Samples inherit the label of their BMU cell (som_i, som_j).
      - 0 means BMU is not inside the mask.

    Important note about "closed contours" on a periodic domain:
      - On a torus, there is no boundary, so the usual "touches boundary => not closed"
        criterion is not applicable. Here we label *all* connected components of the
        low-U mask as regions.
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

    if ignore_nan:
        thr = float(np.nanpercentile(u, float(percentile)))
    else:
        thr = float(np.percentile(u, float(percentile)))

    mask = (u < thr)

    # neighbor offsets
    if connectivity == 4:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1)]
    else:
        nbrs = [(-1,0),(1,0),(0,-1),(0,1),
                (-1,-1),(-1,1),(1,-1),(1,1)]

    visited = np.zeros((m, n), dtype=bool)
    components = []  # list of list of (i,j)

    def step_idx(ii, jj):
        """Apply periodic or clamped indexing."""
        if wrap_x:
            ii = ii % m
        if wrap_y:
            jj = jj % n
        if (0 <= ii < m) and (0 <= jj < n):
            return ii, jj
        return None

    # ---- connected components on a periodic grid ----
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

    # ---- optional ordering: largest region gets label 1 ----
    if sort_by == "size_desc":
        components.sort(key=len, reverse=True)
    elif sort_by != "none":
        raise ValueError("sort_by must be 'size_desc' or 'none'.")

    # ---- label grid ----
    label_grid = np.zeros((m, n), dtype=np.int32)
    for k, cells in enumerate(components, start=1):
        for (i, j) in cells:
            label_grid[i, j] = k

    # ---- map labels to samples ----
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


