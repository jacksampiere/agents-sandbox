"""EEG Embedding Explorer — Streamlit + Plotly dashboard.

Reads precomputed caches and renders an interactive scatter, colored by a selectable label at a
selectable granularity/pooling/projection. **PCA is always shown alongside** the nonlinear
projection (the honesty guardrail); projection params, point counts, and the pretraining-overlap
flag are surfaced. The tool shows *where* representations separate — it never asserts a discovery.

Run: ``uv run streamlit run src/app.py`` (after ``eeg_explorer.precompute`` populates caches).
All analysis lives in the ``eeg_explorer`` package; this file is thin presentation only.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from eeg_explorer.cache import (
    available_granularities,
    available_poolings,
    cache_root,
    labels_path,
    list_encoders,
    read_cache,
    read_manifest,
)
from eeg_explorer.labels import available_labels_for_granularity, broadcast_labels, read_labels
from eeg_explorer.projections import (
    DEFAULT_MIN_DIST,
    DEFAULT_N_NEIGHBORS,
    UMAP_SEED,
    project_pca,
    project_umap,
)
from eeg_explorer.registry import pretraining_overlap

st.set_page_config(page_title="EEG Embedding Explorer", layout="wide")

NONLINEAR_METHODS = ["UMAP"]  # t-SNE not implemented (largely redundant with UMAP)
PROJECTION_METHODS = NONLINEAR_METHODS + ["PCA"]
MIN_POINTS_PCA = 2  # e.g. subject grain of a 1-subject quick build
MIN_POINTS_UMAP = 4  # UMAP's graph construction fails on tinier point sets
# (opacity, 2D marker size, 3D marker size). Epoch grain has tens of thousands of overlapping
# points, so they are faint and small; record/subject grain has few points, so they are solid.
MARKER_STYLE = {"epoch": (0.15, 4, 2), "pooled": (1.0, 9, 5)}


@st.cache_data(show_spinner=False)
def _load_labels(path_str: str) -> pd.DataFrame:
    return read_labels(path_str)


@st.cache_data(show_spinner=False)
def _load_cache(root_str: str, encoder: str, grain: str, pooling: str | None):
    return read_cache(encoder, grain, pooling, root=root_str)


@st.cache_data(show_spinner=False)
def _pca_coords(root_str: str, encoder: str, grain: str, pooling: str | None, n_components: int):
    emb, _ = read_cache(encoder, grain, pooling, root=root_str)
    return project_pca(emb, n_components=n_components)


@st.cache_data(show_spinner=False)
def _umap_coords(
    root_str: str,
    encoder: str,
    grain: str,
    pooling: str | None,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
):
    emb, _ = read_cache(encoder, grain, pooling, root=root_str)
    return project_umap(emb, n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist)


def _color_series(values: pd.Series) -> pd.Series:
    """Continuous labels (e.g. age, n3_pct) get a numeric colorbar; categorical ones get discrete colors."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric if numeric.notna().all() else values.astype(str)


def _scatter(coords, color, title: str, n_components: int, granularity: str):
    df = pd.DataFrame(coords, columns=[f"dim{i + 1}" for i in range(coords.shape[1])])
    df["color"] = color.to_numpy()
    opacity, size_2d, size_3d = MARKER_STYLE["epoch" if granularity == "epoch" else "pooled"]
    common = dict(color="color", title=title, opacity=opacity)
    is_3d = n_components >= 3 and coords.shape[1] >= 3
    if is_3d:
        fig = px.scatter_3d(df, x="dim1", y="dim2", z="dim3", **common)
        fig.update_traces(marker_size=size_3d)
    else:
        fig = px.scatter(df, x="dim1", y="dim2", **common)
        fig.update_traces(marker_size=size_2d)
    if opacity < 1:
        _opaque_legend(fig, is_3d)
    fig.update_layout(legend_title_text="", margin=dict(l=0, r=0, t=40, b=0), height=520)
    return fig


def _opaque_legend(fig, is_3d: bool) -> None:
    """Plotly draws legend markers at the trace's opacity; swap in solid, empty legend proxies.

    Each proxy shares its category's ``legendgroup``, so clicking a legend entry still toggles the
    real (faint) points. Continuous labels use a colorbar, not legend entries, and are untouched.
    """
    for trace in list(fig.data):
        if not trace.showlegend:
            continue
        trace.showlegend = False
        proxy = dict(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(color=trace.marker.color, size=8, opacity=1),
            name=trace.name,
            legendgroup=trace.legendgroup,
            showlegend=True,
        )
        fig.add_trace(go.Scatter3d(z=[None], **proxy) if is_3d else go.Scatter(**proxy))


def main() -> None:
    st.title("EEG Embedding Explorer")
    st.caption(
        "Separation is not signal. This tool shows *where* representations separate to guide "
        "investigation — it does not assert that any separation is meaningful. UMAP inter-cluster "
        "distances and cluster sizes are not meaningful; always read the PCA panel alongside."
    )

    root = cache_root()
    root_str = str(root)
    encoders = list_encoders(root)
    if not encoders:
        st.error(
            f"No caches found under {root}. Run "
            "`PYTHONPATH=src uv run python -m eeg_explorer.precompute` to build them (see README)."
        )
        return

    labels = _load_labels(str(labels_path()))

    with st.sidebar:
        st.header("Controls")
        encoder = st.selectbox("Encoder", encoders, key="encoder")
        grains = available_granularities(encoder, root)
        granularity = st.selectbox("Granularity", grains, key="granularity")

        if granularity == "epoch":
            pooling = None
            st.caption("Pooling: n/a at epoch grain (intra-epoch pooling is an adapter detail).")
        else:
            poolings = available_poolings(encoder, granularity, root)
            pooling = st.selectbox("Pooling (part of the cache key)", poolings, key="pooling")

        label_options = available_labels_for_granularity(labels, granularity)
        label_attr = st.selectbox("Color by label", label_options, key="label")

        method = st.selectbox("Projection method (right panel)", PROJECTION_METHODS, key="method")
        dims = st.radio("Dimensions", ["2D", "3D"], horizontal=True, key="dims")
        n_components = 3 if dims == "3D" else 2

        n_neighbors, min_dist = DEFAULT_N_NEIGHBORS, DEFAULT_MIN_DIST
        if method == "UMAP":
            n_neighbors = st.slider(
                "UMAP n_neighbors", 2, 50, DEFAULT_N_NEIGHBORS, key="n_neighbors"
            )
            min_dist = st.slider("UMAP min_dist", 0.0, 0.99, DEFAULT_MIN_DIST, 0.01, key="min_dist")

    _, index = _load_cache(root_str, encoder, granularity, pooling)
    color = _color_series(broadcast_labels(labels, index, label_attr))

    manifest = read_manifest(encoder, root)
    viz_dataset = manifest.get("source_dataset", "")
    pretraining = manifest.get("pretraining_datasets", [])
    overlaps = pretraining_overlap(viz_dataset, pretraining)

    c1, c2, c3 = st.columns(3)
    c1.metric("Points", f"{len(index):,}", help=f"{granularity} grain")
    c2.metric("Granularity", granularity)
    c3.metric("Embedding dim", manifest.get("embedding_dim", "?"))

    with st.expander(f"Point counts per {label_attr!r} value (check for imbalance)"):
        if pd.api.types.is_numeric_dtype(color):
            st.write(
                f"Continuous label: {color.notna().sum():,} points with values, "
                f"range {color.min():g} to {color.max():g}."
            )
        else:
            counts = color.value_counts().rename_axis(label_attr).reset_index(name="points")
            st.dataframe(counts, hide_index=True)

    if overlaps:
        st.warning(
            f"⚠️ Pretraining overlap: the visualization dataset ({viz_dataset!r}) appears in "
            f"{encoder}'s pretraining corpus {pretraining}. Apparent separation may reflect "
            "memorization, not genuine structure."
        )
    else:
        st.info(
            f"No pretraining overlap: visualization dataset = {viz_dataset!r}; "
            f"{encoder} pretraining = {pretraining}."
        )

    if len(index) < MIN_POINTS_PCA:
        st.info(f"Only {len(index)} point(s) at {granularity} grain — too few to project.")
        return

    left, right = st.columns(2)
    with left:
        pca = _pca_coords(root_str, encoder, granularity, pooling, n_components)
        st.plotly_chart(
            _scatter(pca, color, "PCA (linear sanity check)", n_components, granularity),
            width="stretch",
        )
        st.caption("PCA is deterministic; distances are meaningful. This is the honesty guardrail.")
    with right:
        if method == "UMAP" and len(index) < MIN_POINTS_UMAP:
            st.info(
                f"Only {len(index)} points at {granularity} grain — too few for UMAP "
                f"(needs {MIN_POINTS_UMAP}+). See the PCA panel."
            )
        elif method == "UMAP":
            coords = _umap_coords(
                root_str, encoder, granularity, pooling, n_components, n_neighbors, min_dist
            )
            title = f"UMAP (n_neighbors={n_neighbors}, min_dist={min_dist:g}, seed={UMAP_SEED})"
            st.plotly_chart(
                _scatter(coords, color, title, n_components, granularity), width="stretch"
            )
            st.caption("UMAP distances/sizes are NOT meaningful; params shown above.")
        else:
            st.plotly_chart(
                _scatter(pca, color, "PCA (secondary panel)", n_components, granularity),
                width="stretch",
            )
            st.caption("Same linear PCA as the left panel.")


main()
