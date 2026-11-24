"""Exploratory 3D mitochondrial instance morphometry. Python 3.10+.

Run `python mitotyping.py --help`; measurement conventions are in README.md.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist
from skimage.measure import marching_cubes, mesh_surface_area, regionprops
from skeleton_analysis import analyze_skeleton, skeleton_measurements
from skeleton_options import SkeletonOptions
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import tifffile

FEATURES = ["volume_um3", "surface_area_um2", "sa_to_volume_um_inv",
            "sphericity", "elongation", "flatness", "feret_max_um",
            "skeleton_length_um", "branch_count", "branch_point_count",
            "endpoint_count", "mean_branch_length_um", "tortuosity",
            "mbi_um_inv", "mci"]
# Retain independent measurements for exploratory modeling; export all 15.
DEFAULT_MODEL_FEATURES = ["volume_um3", "sphericity", "elongation", "flatness",
                          "skeleton_length_um", "branch_count",
                          "branch_point_count", "endpoint_count", "tortuosity"]
LOG = logging.getLogger("mitotyping")


def max_feret(vertices):
    """Exact mesh-vertex diameter with bounded distance-matrix memory."""
    try:
        points = vertices[ConvexHull(vertices).vertices]
    except QhullError:
        points = vertices
    maximum = 0.0
    for start in range(0, len(points), 512):
        for other in range(start, len(points), 512):
            maximum = max(maximum, float(cdist(points[start:start + 512],
                                              points[other:other + 512]).max()))
    return maximum


def measure_object(mask, spacing, min_terminal_length_um=1.0, min_side_length_um=2.0,
                   keep_largest=False, backbone_overlap="any", return_skeletons=False,
                   skeleton_mode="full", skeleton_options=None):
    spacing = np.asarray(spacing, dtype=float)
    padded = np.pad(mask, 1)
    vertices, faces, _, _ = marching_cubes(padded.astype(np.float32), 0.5, spacing=spacing)
    volume = float(mask.sum() * np.prod(spacing))
    area = float(mesh_surface_area(vertices, faces))
    coords = np.argwhere(mask) * spacing
    # Uniform voxel interiors contribute spacing^2/12 to spatial covariance.
    centered = coords - coords.mean(axis=0)
    covariance = centered.T @ centered / len(coords) + np.diag(spacing ** 2 / 12)
    eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
    result = dict(volume_um3=volume, surface_area_um2=area,
                  sa_to_volume_um_inv=area / volume,
                  sphericity=float(np.cbrt(np.pi) * (6 * volume) ** (2 / 3) / area),
                  elongation=float(np.sqrt(eigenvalues[0] / eigenvalues[1])),
                  flatness=float(np.sqrt(eigenvalues[1] / eigenvalues[2])),
                  feret_max_um=max_feret(vertices),
                  mci=area ** 3 / (36 * np.pi * volume ** 2))
    network, branches, artifacts = analyze_skeleton(mask, spacing, min_terminal_length_um,
                                                   min_side_length_um, keep_largest, backbone_overlap, skeleton_mode,
                                                   options=skeleton_options)
    result.update(network)
    if return_skeletons:
        return result, branches, artifacts
    return result, branches


def read_labels(path):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        axes = series.axes
        data = series.asarray()
    # Remove only singleton dimensions; ambiguous non-singleton T/C are rejected.
    if data.ndim > 3:
        keep = [i for i, n in enumerate(data.shape) if n != 1]
        axes = "".join(axes[i] for i in keep)
        data = np.squeeze(data)
    if data.ndim != 3 or axes not in ("ZYX", "QYX", "IYX"):
        raise ValueError(f"Expected a single ZYX stack (generic QYX/IYX accepted), got {axes} {data.shape}")
    if data.dtype.kind not in "uib" or (data.dtype.kind == "i" and data.min() < 0):
        raise ValueError("Instance TIFF must contain nonnegative integers; 0 is background.")
    return data


def apply_fragment_policy(mask, min_largest_fraction=0.99):
    """Remove detached fragments only when one 26-connected component dominates.

    Fractions refer to the whole original label, not each fragment separately.
    Rejected labels retain their original mask for descriptive export and QC.
    """
    if not np.isfinite(min_largest_fraction) or not 0.5 < min_largest_fraction <= 1:
        raise ValueError("Largest-component fraction must be in (0.5, 1].")
    components, count = ndi.label(mask, structure=np.ones((3, 3, 3)))
    original_count = int(np.count_nonzero(mask))
    if not original_count:
        raise ValueError("Cannot apply fragment policy to an empty object.")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    largest_id = int(np.argmax(sizes))
    largest_count = int(sizes[largest_id])
    fraction = largest_count / original_count
    rescued = count > 1 and fraction >= min_largest_fraction
    retained = components == largest_id if rescued else np.asarray(mask, bool).copy()
    retained_count = int(retained.sum())
    return retained, dict(original_voxel_count=original_count,
                          retained_voxel_count=retained_count,
                          removed_voxel_count=original_count - retained_count,
                          removed_volume_fraction=(original_count - retained_count) / original_count,
                          component_count=int(count),
                          retained_component_count=1 if rescued else int(count),
                          largest_component_voxel_count=largest_count,
                          largest_component_fraction=fraction,
                          minor_fragments_removed=bool(rescued))


def touches_stack_border(mask, slices, stack_shape):
    """Test occupied boundary voxels, allowing removed fragments at stack edges."""
    return any((s.start == 0 and np.take(mask, 0, axis=k).any())
               or (s.stop == stack_shape[k] and np.take(mask, -1, axis=k).any())
               for k, s in enumerate(slices))


def extract(manifest, args, out):
    rows, branch_rows, classification_rows = [], [], []
    for sample_index, sample in enumerate(manifest.to_dict("records")):
        LOG.info("Measuring %s", sample["sample_id"])
        labels = read_labels(sample["path"])
        save_skeletons = getattr(args, "save_skeletons", False)
        skeleton_volumes = {stage: np.zeros_like(labels) for stage in ("raw", "pruned", "backbone", "kept")} if save_skeletons else {}
        spacing = np.array([sample[k] for k in ("z_um", "y_um", "x_um")], dtype=float)
        # Compact the IDs once so sparse uint32 labels do not allocate an array
        # sized by the largest original ID; never split or merge instances.
        ids, inverse = np.unique(labels, return_inverse=True)
        compact = inverse.reshape(labels.shape) + 1
        for region in regionprops(compact):
            original_id = int(ids[region.label - 1])
            if original_id == 0:
                continue
            slices = region.slice
            original_mask = region.image
            original_border = touches_stack_border(original_mask, slices, labels.shape)
            mask, fragment_info = apply_fragment_policy(
                original_mask, getattr(args, "min_largest_component_fraction", 0.99))
            flags = []
            components = fragment_info["retained_component_count"]
            border = touches_stack_border(mask, slices, labels.shape)
            if fragment_info["minor_fragments_removed"]:
                flags.append("minor_fragments_removed")
            if border:
                flags.append("touches_border")
            if components > 1:
                flags.append("disconnected_label")
            if mask.sum() < args.min_voxels:
                flags.append("small_object")
            base = {k: sample[k] for k in ("sample_id", "condition", "replicate")}
            base.update(label_id=original_id, path=str(sample["path"]),
                        voxel_count=fragment_info["retained_voxel_count"], **fragment_info,
                        touches_border=bool(border), original_touches_border=bool(original_border),
                        **dict(zip(("z_um", "y_um", "x_um"), spacing)))
            try:
                result, branches, artifacts = measure_object(
                    mask, spacing, getattr(args, "min_terminal_length", 1.0),
                    getattr(args, "min_side_length", 2.0),
                    getattr(args, "keep_largest_skeleton_component", False),
                    getattr(args, "backbone_overlap", "any"), return_skeletons=True,
                    skeleton_mode=getattr(args, "skeleton_mode", "full"),
                    skeleton_options=SkeletonOptions(
                        method=getattr(args, 'skeleton_method', 'lee'),
                        smoothing_um=getattr(args, 'skeleton_smoothing_um', 0.0),
                        fill_cavities=getattr(args, 'skeleton_fill_cavities', False),
                        teasar_scale=getattr(args, 'teasar_scale', 1.5),
                        teasar_const_um=getattr(args, 'teasar_const_um', .05)))
                for stage, volume in skeleton_volumes.items():
                    volume[slices][artifacts[stage]] = original_id
                classification_rows.extend(dict(sample_id=sample["sample_id"], label_id=original_id, **row)
                                           for row in artifacts["classification"].to_dict("records"))
                if result["skeleton_length_um"] == 0:
                    flags.append("zero_skeleton_length")
                if result["skeleton_components"] > 1:
                    flags.append("disconnected_skeleton")
                if not np.isfinite(result["tortuosity"]):
                    flags.append("undefined_tortuosity")
                if result["sphericity"] > 1:
                    flags.append("sphericity_above_one")
                base.update(result)
                for index, branch in enumerate(branches):
                    branch_rows.append({"sample_id": sample["sample_id"], "label_id": original_id,
                                        "branch_id": index, **branch})
            except (ValueError, RuntimeError, MemoryError) as error:
                LOG.warning("%s label %s: %s", sample["sample_id"], original_id, error)
                flags.append("measurement_failed")
                base["measurement_error"] = str(error)
            base["qc_flags"] = ";".join(flags)
            base["qc_eligible"] = not (components > 1 or mask.sum() < args.min_voxels
                                       or (border and not args.include_border)
                                       or "measurement_failed" in flags
                                       or "disconnected_skeleton" in flags)
            rows.append(base)
        if save_skeletons:
            directory = out / "skeletons" / f"sample_{sample_index:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "sample_id.txt").write_text(str(sample["sample_id"]), encoding="utf-8")
            for stage, volume in skeleton_volumes.items():
                tifffile.imwrite(directory / f"{stage}_labels.tif", volume, photometric="minisblack",
                                 metadata={"axes": "ZYX", "spacing_zyx_um": spacing.tolist()})
    frame = pd.DataFrame(rows)
    for feature in FEATURES:
        if feature not in frame:
            frame[feature] = np.nan
    frame.to_csv(out / "features.csv", index=False)
    pd.DataFrame(branch_rows, columns=["sample_id", "label_id", "branch_id", "length_um",
                                       "branch_type", "closed_loop", "euclidean_distance_um",
                                       "tortuosity"]).to_csv(out / "branches.csv", index=False)
    pd.DataFrame(classification_rows).to_csv(out / "branch_classification.csv", index=False)
    return frame


def distributions(frame, out, seed):
    plots = out / "distributions"
    plots.mkdir(exist_ok=True)
    eligible = frame.loc[frame.qc_eligible].copy()
    summary, histograms, cdfs, mixtures = [], [], [], []
    sample_histograms, sample_cdfs = [], []
    for feature in FEATURES:
        values = eligible[feature].replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        edges = np.histogram_bin_edges(values, bins="fd")
        if len(edges) > 201:
            edges = np.linspace(values.min(), values.max(), 201)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for condition, group in eligible.groupby("condition", sort=True):
            x = np.sort(group[feature].to_numpy(dtype=float))
            x = x[np.isfinite(x)]
            if not len(x):
                continue
            counts, _ = np.histogram(x, bins=edges)
            axes[0].stairs(counts / len(x), edges, label=str(condition))
            # Include the initial zero to show the ECDF correctly below min(x).
            axes[1].step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)],
                         where="post", label=str(condition))
            for lo, hi, count in zip(edges[:-1], edges[1:], counts):
                histograms.append(dict(condition=condition, feature=feature, left=lo,
                                       right=hi, count=int(count), proportion=count / len(x)))
            cdfs.extend(dict(condition=condition, feature=feature, value=value, cumulative=rank / len(x))
                        for rank, value in enumerate(x, 1))
            # Exploratory BIC on raw values: components are NOT a modality test.
            if len(x) >= 20 and np.std(x) > 0:
                standardized = (x - x.mean()) / x.std()
                for components in range(1, min(4, len(np.unique(x))) + 1):
                    model = GaussianMixture(components, random_state=seed, n_init=3,
                                            reg_covar=1e-5).fit(standardized[:, None])
                    mixtures.append(dict(condition=condition, feature=feature,
                                         components=components, bic=model.bic(standardized[:, None]),
                                         n=len(x), scale="raw values, standardized"))
        for axis in axes:
            axis.set_xlabel(feature)
            axis.legend(fontsize=8)
        axes[0].set_ylabel("Proportion per bin")
        axes[1].set_ylabel("Cumulative proportion")
        fig.tight_layout()
        fig.savefig(plots / f"{feature}.png", dpi=160)
        plt.close(fig)
        for keys, group in eligible.groupby(["sample_id", "condition", "replicate"]):
            x = group[feature].replace([np.inf, -np.inf], np.nan).dropna()
            identifiers = dict(zip(("sample_id", "condition", "replicate"), keys))
            summary.append(dict(identifiers,
                                feature=feature, n=len(x), mean=x.mean(), median=x.median(),
                                std=x.std(), q25=x.quantile(.25), q75=x.quantile(.75)))
            if len(x):
                counts, _ = np.histogram(x, bins=edges)
                sample_histograms.extend(dict(identifiers, feature=feature, left=lo, right=hi,
                                              count=int(count), proportion=count / len(x))
                                         for lo, hi, count in zip(edges[:-1], edges[1:], counts))
                sample_cdfs.extend(dict(identifiers, feature=feature, value=value, cumulative=rank / len(x))
                                   for rank, value in enumerate(np.sort(x), 1))
    pd.DataFrame(summary).to_csv(out / "sample_feature_summaries.csv", index=False)
    pd.DataFrame(histograms).to_csv(out / "histogram_bins.csv", index=False)
    pd.DataFrame(cdfs).to_csv(out / "ecdf.csv", index=False)
    pd.DataFrame(sample_histograms).to_csv(out / "histogram_bins_by_sample.csv", index=False)
    pd.DataFrame(sample_cdfs).to_csv(out / "ecdf_by_sample.csv", index=False)
    pd.DataFrame(mixtures).to_csv(out / "exploratory_mixture_bic.csv", index=False)
    return eligible


def scatter_plots(frame, columns, out, prefix):
    if len(columns) < 2:
        return
    for color in ("condition", "cluster"):
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, group in frame.groupby(color):
            ax.scatter(group[columns[0]], group[columns[1]], s=10, alpha=.6, label=str(name))
        ax.set(xlabel=columns[0], ylabel=columns[1])
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{prefix}_by_{color}.png", dpi=160)
        plt.close(fig)


def cluster_frequencies(assignments, manifest, out):
    categories = sorted(assignments.cluster.unique())
    records = []
    for sample in manifest.to_dict("records"):
        group = assignments.loc[assignments.sample_id == sample["sample_id"]]
        for cluster in categories:
            count = int((group.cluster == cluster).sum())
            records.append(dict(sample_id=sample["sample_id"], condition=sample["condition"],
                                replicate=sample["replicate"], cluster=cluster, count=count,
                                n_total=len(group), percent=100 * count / len(group) if len(group) else np.nan))
    counts = pd.DataFrame(records)
    counts.to_csv(out / "cluster_frequencies_by_sample.csv", index=False)
    if not counts.empty:
        pooled = counts.groupby(["condition", "cluster"])[["count", "n_total"]].sum().reset_index()
        pooled["percent"] = 100 * pooled["count"] / pooled["n_total"].replace(0, np.nan)
        pooled.to_csv(out / "cluster_frequencies_pooled.csv", index=False)
        # Aggregate technical samples within replicate before equal-replicate summaries.
        replicate = counts.groupby(["condition", "replicate", "cluster"])[["count", "n_total"]].sum().reset_index()
        replicate["percent"] = 100 * replicate["count"] / replicate["n_total"].replace(0, np.nan)
        replicate.to_csv(out / "cluster_frequencies_by_replicate.csv", index=False)
        replicate.groupby(["condition", "cluster"])["percent"].agg(["mean", "std", "count"]).to_csv(
            out / "cluster_percent_replicate_summary.csv")


def analyze(frame, manifest, args, out):
    eligible = distributions(frame, out, args.seed)
    metadata = {"status": "pending", "seed": args.seed,
                "exact_identity": "mci = sphericity ** -3",
                "default_exclusions": "surface_area, SA/V, Feret, mean branch length, MBI, MCI omitted from default model to reduce derived/size redundancy",
                "warnings": ["Exploratory clusters require stability and biological validation.",
                             "Mixture component count does not establish number of modes."]}
    if eligible.empty:
        metadata["status"] = "No QC-eligible objects"
        assignments = frame.copy()
        assignments["cluster"] = "excluded_qc"
        assignments.to_csv(out / "assignments.csv", index=False)
        cluster_frequencies(assignments, manifest, out)
        return metadata
    for method in ("pearson", "spearman"):
        eligible[FEATURES].corr(method=method).to_csv(out / f"correlation_{method}.csv")
    columns = args.model_features.split(",") if args.model_features else DEFAULT_MODEL_FEATURES.copy()
    if set(columns) - set(FEATURES):
        raise ValueError("Unknown model features: " + str(set(columns) - set(FEATURES)))
    if "mci" in columns and "sphericity" in columns:
        raise ValueError("Use either MCI or sphericity in the model, not both.")
    values = eligible[columns].replace([np.inf, -np.inf], np.nan)
    # Complete cases avoid inventing tortuosity for loops or point skeletons.
    complete = values.notna().all(axis=1)
    selected = eligible.loc[complete].copy()
    values = values.loc[complete].copy()
    assignments = frame.copy()
    assignments["cluster"] = "excluded_qc"
    assignments.loc[eligible.index, "cluster"] = "excluded_missing"
    metadata.update(n_qc_eligible=len(eligible), n_complete_cases=len(values),
                    n_missing_excluded=int((~complete).sum()), transform=args.transform,
                    missing_counts_by_selected_feature={c: int((~np.isfinite(eligible[c])).sum()) for c in columns})
    if args.transform == "log1p":
        for col in columns:
            if col != "sphericity":
                values[col] = np.log1p(values[col])
    # Correlation pruning uses absolute Spearman correlation, independent of scale.
    constants = [c for c in columns if values[c].nunique() < 2]
    values = values.drop(columns=constants)
    correlation = values.corr(method="spearman").abs()
    retained, dropped = [], []
    for col in values:
        if any(correlation.loc[col, previous] >= args.correlation_threshold for previous in retained):
            dropped.append(col)
        else:
            retained.append(col)
    metadata.update(constant_features=constants, correlation_pruned=dropped, retained_features=retained)
    if len(values) < 3 or not retained:
        assignments.loc[selected.index, "cluster"] = "not_fitted"
        assignments.to_csv(out / "assignments.csv", index=False)
        cluster_frequencies(assignments, manifest, out)
        metadata["status"] = "Insufficient complete objects or variable features for PCA"
        return metadata
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values[retained])
    pd.DataFrame(scaled, index=selected.index, columns=retained).assign(
        sample_id=selected.sample_id, label_id=selected.label_id).to_csv(out / "standardized_features.csv", index=False)
    pca = PCA(n_components=args.pca_variance, svd_solver="full")
    scores = pca.fit_transform(scaled)
    pc_columns = [f"PC{i + 1}" for i in range(scores.shape[1])]
    pd.DataFrame(pca.components_.T, index=retained, columns=pc_columns).to_csv(out / "pca_components.csv")
    pd.DataFrame({"component": pc_columns, "explained_variance_ratio": pca.explained_variance_ratio_,
                  "cumulative": np.cumsum(pca.explained_variance_ratio_)}).to_csv(out / "pca_variance.csv", index=False)
    metadata.update(scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
                    pca_mean=pca.mean_.tolist(), pca_components=pca.components_.tolist())
    representation = scores if args.cluster_space == "pca" else scaled
    labels = np.full(len(selected), -1, dtype=int)
    probabilities = np.zeros(len(selected))
    if len(selected) >= max(args.min_cluster_size, args.min_samples):
        model = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                        allow_single_cluster=False).fit(representation)
        labels, probabilities = model.labels_, model.probabilities_
    else:
        metadata["warnings"].append("Too few complete objects for configured HDBSCAN; marked unassigned.")
    selected["cluster"] = ["unassigned" if label == -1 else f"cluster_{label}" for label in labels]
    assignments.loc[selected.index, "cluster"] = selected.cluster
    assignments.loc[selected.index, "cluster_probability"] = probabilities
    for i, col in enumerate(pc_columns):
        selected[col] = scores[:, i]
        assignments.loc[selected.index, col] = scores[:, i]
    scatter_plots(selected, pc_columns, out, "pca")
    if not args.skip_umap and len(selected) >= 4:
        import umap
        embedding = umap.UMAP(n_neighbors=min(args.umap_neighbors, len(selected) - 1),
                              min_dist=.1, random_state=args.seed, n_jobs=1,
                              init="random").fit_transform(representation)
        for i in range(2):
            selected[f"UMAP{i+1}"] = embedding[:, i]
            assignments.loc[selected.index, f"UMAP{i+1}"] = embedding[:, i]
        scatter_plots(selected, ["UMAP1", "UMAP2"], out, "umap")
    assignments.to_csv(out / "assignments.csv", index=False)
    cluster_frequencies(assignments, manifest, out)
    selected.groupby("cluster")[FEATURES].median().to_csv(out / "cluster_median_profiles.csv")
    # Parameter sensitivity in a fixed representation, including noise in ARI.
    sensitivity = []
    for size in sorted({max(2, args.min_cluster_size // 2), args.min_cluster_size, args.min_cluster_size * 2}):
        if len(selected) < max(size, args.min_samples):
            continue
        alternative = HDBSCAN(min_cluster_size=size, min_samples=args.min_samples).fit_predict(representation)
        sensitivity.append(dict(min_cluster_size=size, min_samples=args.min_samples,
                                adjusted_rand_including_noise=adjusted_rand_score(labels, alternative),
                                n_clusters=len(set(alternative) - {-1}), noise_fraction=float(np.mean(alternative == -1))))
    pd.DataFrame(sensitivity).to_csv(out / "cluster_parameter_sensitivity.csv", index=False)
    metadata["n_clusters"] = len(set(labels) - {-1})
    metadata["noise_fraction"] = float(np.mean(labels == -1))
    nonnoise = labels >= 0
    if 1 < len(set(labels[nonnoise])) < nonnoise.sum():
        metadata["silhouette_excluding_noise"] = float(silhouette_score(
            representation[nonnoise], labels[nonnoise], sample_size=min(5000, int(nonnoise.sum())),
            random_state=args.seed))
    metadata["status"] = "complete"
    return metadata


def load_manifest(args):
    if args.manifest:
        path = Path(args.manifest).resolve()
        frame = pd.read_csv(path, dtype={"sample_id": str, "condition": str, "replicate": str})
        required = {"path", "sample_id", "condition", "replicate", "z_um", "y_um", "x_um"}
        if required - set(frame.columns):
            raise ValueError(f"Manifest missing columns: {required - set(frame.columns)}")
        frame["path"] = frame.path.map(lambda p: str((path.parent / str(p)).resolve()))
    else:
        if not args.spacing:
            raise ValueError("--spacing Z Y X (micrometers) is required with --input")
        path = Path(args.input).resolve()
        frame = pd.DataFrame([dict(path=str(path), sample_id=path.stem, condition=args.condition,
                                   replicate=args.replicate, **dict(zip(("z_um", "y_um", "x_um"), args.spacing)))])
    if frame.empty or frame[["sample_id", "condition", "replicate", "path"]].isna().any().any():
        raise ValueError("Manifest must contain samples and nonmissing metadata.")
    if frame.sample_id.duplicated().any():
        raise ValueError("sample_id must be unique per input stack")
    spacing = frame[["z_um", "y_um", "x_um"]].to_numpy(dtype=float)
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("All voxel spacings must be finite and positive.")
    for p in frame.path:
        if not Path(p).is_file():
            raise ValueError(f"Input TIFF does not exist: {p}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="Single 3D instance-labeled TIFF")
    source.add_argument("--manifest", help="CSV with path,sample_id,condition,replicate,z_um,y_um,x_um")
    parser.add_argument("--spacing", nargs=3, type=float, metavar=("Z", "Y", "X"))
    parser.add_argument("--condition", default="unspecified")
    parser.add_argument("--replicate", default="1")
    parser.add_argument("--output", required=True, help="New or empty output directory")
    parser.add_argument("--min-voxels", type=int, default=10)
    parser.add_argument("--min-largest-component-fraction", type=float, default=0.99,
                        help="Rescue disconnected labels when their largest 26-connected component retains at least this fraction; 1 restores strict exclusion")
    parser.add_argument("--include-border", action="store_true")
    parser.add_argument("--skeleton-mode", choices=("full", "reference"), default="full",
                        help="full retains all skeleton paths; reference selects backbone + accepted side branches")
    parser.add_argument('--skeleton-method', choices=('lee', 'teasar'), default='lee')
    parser.add_argument('--skeleton-smoothing-um', type=float, default=0.0, help='Skeleton-only Gaussian sigma in physical um; does not change morphology mask')
    parser.add_argument('--skeleton-fill-cavities', action='store_true', help='Fill enclosed cavities in skeleton source only; changes topology')
    parser.add_argument('--teasar-scale', type=float, default=1.5)
    parser.add_argument('--teasar-const-um', type=float, default=.05)
    parser.add_argument("--min-terminal-length", type=float, default=1.0, help="Prune terminal branches shorter than this um; default 1; 0 disables pruning")
    parser.add_argument("--min-side-length", type=float, default=2.0, help="Minimum accepted side branch length in um")
    parser.add_argument("--keep-largest-skeleton-component", action="store_true")
    parser.add_argument("--backbone-overlap", choices=("any", "nonjunction"), default="any",
                        help="any matches reference; nonjunction excludes shared junction voxels from backbone-overlap classification")
    parser.add_argument("--save-skeletons", action="store_true", help="Save raw, pruned, backbone and accepted skeleton label TIFFs")
    parser.add_argument("--model-features", help="Comma-separated feature names overriding defaults")
    parser.add_argument("--transform", choices=("none", "log1p"), default="log1p")
    parser.add_argument("--correlation-threshold", type=float, default=.95)
    parser.add_argument("--pca-variance", type=float, default=.95)
    parser.add_argument("--cluster-space", choices=("pca", "standardized"), default="pca")
    parser.add_argument("--min-cluster-size", type=int, default=20)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--umap-neighbors", type=int, default=15)
    parser.add_argument("--skip-umap", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        SkeletonOptions(args.skeleton_method, args.skeleton_smoothing_um, args.skeleton_fill_cavities,
                        args.teasar_scale, args.teasar_const_um).validate()
        if args.skeleton_method == 'teasar':
            import kimimaro
    except (ValueError, ImportError) as error:
        parser.error(str(error))
    if not 0 < args.pca_variance < 1 or not 0 < args.correlation_threshold <= 1:
        parser.error("PCA variance must be in (0,1); correlation threshold in (0,1].")
    if args.min_voxels < 1 or args.min_cluster_size < 2 or args.min_samples < 1 or args.umap_neighbors < 2:
        parser.error("Invalid minimum size or neighborhood setting.")
    if any(not np.isfinite(v) or v < 0 for v in (args.min_terminal_length, args.min_side_length)):
        parser.error("Skeleton length thresholds must be finite and nonnegative.")
    if not np.isfinite(args.min_largest_component_fraction) or not 0.5 < args.min_largest_component_fraction <= 1:
        parser.error("Largest-component fraction must be in (0.5, 1].")
    out = Path(args.output).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Output directory must be new or empty to avoid stale/mixed results.")
    manifest = load_manifest(args)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")])
    manifest.to_csv(out / "resolved_manifest.csv", index=False)
    metadata = {"arguments": vars(args), "python": sys.version,
                "skeleton_backend_version": (importlib.metadata.version('kimimaro') if args.skeleton_method == 'teasar'
                                             else importlib.metadata.version('scikit-image')),
                "versions": {package: importlib.metadata.version(package) for package in
                             ("numpy", "scipy", "pandas", "scikit-image", "scikit-learn", "skan", "tifffile", "matplotlib", "umap-learn")},
                "fragment_policy": {"connectivity": 26,
                                    "min_largest_component_fraction": args.min_largest_component_fraction,
                                    "action": "measure largest component if threshold met; otherwise retain disconnected-label QC exclusion",
                                    "scope": "all morphology and skeleton features; input TIFF unchanged"},
                "skeleton_conventions": {"grid": "native, no resampling; minor-fragment policy applied before all measurements",
                                         "backend": args.skeleton_method + ' + voxel/Skan path measurements',
                                         "skeleton_only_smoothing_um": args.skeleton_smoothing_um,
                                         "skeleton_only_fill_cavities": args.skeleton_fill_cavities,
                                         "mode": args.skeleton_mode,
                                         "length": ("sum of Skan branch lengths on full retained mask" if args.skeleton_mode == "full"
                                                    else "backbone Skan length + accepted side branch lengths"),
                                         "branch_points": "26-connected junction regions; junction_voxel_count also exported",
                                         "backbone_search": "longest endpoint-to-any-node geodesic, matching supplied code"}}
    try:
        frame = extract(manifest, args, out)
        if frame.empty:
            metadata["analysis"] = {"status": "No foreground labels found"}
        else:
            metadata["analysis"] = analyze(frame, manifest, args, out)
    except Exception as error:
        metadata["error"] = str(error)
        raise
    finally:
        (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    LOG.info("Results written to %s", out)


if __name__ == "__main__":
    main()
