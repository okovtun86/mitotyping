"""Native-grid skeleton analysis adapted from the supplied Dean-lab snippet.

No object-mask preprocessing. Reference quirks are deliberate and documented:
endpoint-to-any-node geodesic search; any-voxel backbone overlap by default;
6-connectivity only for the optional largest-component fallback.
"""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
from scipy import ndimage as ndi, sparse
from scipy.sparse import csgraph
from skimage.morphology import skeletonize
from skan import Skeleton, summarize
from skan.csr import skeleton_to_csgraph
from skeleton_options import generate_skeleton, SkeletonOptions


class _TrianglePath:
    """Minimal path-coordinate interface for Skan's three-node-cycle edge case."""

    def __init__(self, coordinates):
        self.coordinates = coordinates

    def path_coordinates(self, path_id):
        if path_id != 0:
            raise IndexError(path_id)
        return self.coordinates.copy()


def _triangle_table(skeleton, spacing):
    # Skan 0.13.1 allocates too few path pointers for a lone three-node cycle.
    # Validate the actual Skan graph before handling this specific failure.
    graph, coordinates = skeleton_to_csgraph(skeleton, spacing=spacing)
    degree = np.diff(graph.indptr)
    active = np.flatnonzero(degree)
    if len(active) != 3 or graph.nnz != 6 or not np.all(degree[active] == 2):
        return None
    a, b, c = active
    path = np.array([a, b, c, a])
    coords = np.column_stack(coordinates)[path]
    length = float(sum(float(graph[u, v]) for u, v in zip(path[:-1], path[1:])))
    table = pd.DataFrame([dict(skeleton_id=0, node_id_src=int(a), node_id_dst=int(a),
                               branch_distance=length, branch_type=3,
                               euclidean_distance=0.0)])
    return _TrianglePath(coords), table


def compute_skeleton_degree(skeleton):
    binary = np.asarray(skeleton, dtype=bool)
    return ndi.convolve(binary.astype(np.uint8), np.ones((3, 3, 3), np.uint8),
                        mode="constant", cval=0) - binary.astype(np.uint8)


def has_edge(skeleton):
    return bool(np.any(skeleton & (compute_skeleton_degree(skeleton) > 0)))


def keep_largest_component(skeleton):
    # Match ndi.label(binary) in the supplied snippet (6-connectivity in 3D).
    labels, n = ndi.label(skeleton)
    if n <= 1:
        return skeleton.copy()
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == np.argmax(sizes)


def skan_table(skeleton, spacing):
    connected_voxels = int(np.count_nonzero(skeleton & (compute_skeleton_degree(skeleton) > 0)))
    if connected_voxels == 0:
        return None, pd.DataFrame()
    # Check before construction: the affected Skan/Numba routine can write past
    # its undersized pointer buffer before SciPy reports the resulting error.
    if connected_voxels == 3:
        fallback = _triangle_table(skeleton, spacing)
        if fallback is not None:
            return fallback
    try:
        sk = Skeleton(skeleton, spacing=spacing)
    except ValueError as error:
        if "index pointer size 1 should be 2" not in str(error):
            raise
        fallback = _triangle_table(skeleton, spacing)
        if fallback is None:
            raise
        return fallback
    table = summarize(sk, separator="_").reset_index(drop=True)
    table.columns = [c.replace("-", "_") for c in table.columns]
    return sk, table


def prune_short_terminal_branches(skeleton, spacing, min_length_um=1.0,
                                  max_iter=20, keep_largest=False):
    """Reference pruning: remove type-1 tips while preserving degree >=3 voxels."""
    skeleton = np.asarray(skeleton, bool).copy()
    for _ in range(max_iter):
        sk, table = skan_table(skeleton, spacing)
        if table.empty:
            break
        degree = compute_skeleton_degree(skeleton)
        updated = skeleton.copy()
        for pid, row in table.iterrows():
            if int(row.branch_type) == 1 and row.branch_distance < min_length_um:
                coords = np.round(sk.path_coordinates(pid)).astype(int)
                removable = degree[tuple(coords.T)] < 3
                updated[tuple(coords[removable].T)] = False
        changed = not np.array_equal(updated, skeleton)
        skeleton = updated
        if keep_largest and skeleton.any():
            skeleton = keep_largest_component(skeleton)
        if not changed:
            break
    return skeleton


def longest_geodesic_path_mask(skeleton, spacing):
    """Match reference: longest finite endpoint-to-ANY-node shortest path.

    The supplied docstring says endpoint-to-endpoint, but its argmax searches
    all destination nodes. Preserve its actual calculation for comparability.
    """
    coords = np.argwhere(skeleton)
    if len(coords) <= 2:
        return skeleton.copy()
    degree = compute_skeleton_degree(skeleton)
    endpoint_coords = np.argwhere(skeleton & (degree == 1))
    if len(endpoint_coords) < 2:
        return keep_largest_component(skeleton)
    index = np.full(skeleton.shape, -1, dtype=np.int32)
    index[tuple(coords.T)] = np.arange(len(coords))
    rows, cols, weights = [], [], []
    shape = np.array(skeleton.shape)
    # Same coordinate and neighbor ordering as the reference for tie breaking.
    for offset in itertools.product((-1, 0, 1), repeat=3):
        if not any(offset):
            continue
        neighbors = coords + offset
        valid = np.all((neighbors >= 0) & (neighbors < shape), axis=1)
        source = np.flatnonzero(valid)
        target = index[tuple(neighbors[valid].T)]
        present = target >= 0
        rows.extend(source[present])
        cols.extend(target[present])
        weights.extend([float(np.linalg.norm(np.asarray(offset) * spacing))] * int(present.sum()))
    graph = sparse.csr_matrix((weights, (rows, cols)), shape=(len(coords), len(coords)))
    endpoint_ids = index[tuple(endpoint_coords.T)]
    # One source at a time avoids endpoint_count × node_count memory growth.
    best_distance, best_start, best_end, best_predecessors = -np.inf, None, None, None
    for start in endpoint_ids:
        distances, predecessors = csgraph.dijkstra(graph, directed=False, indices=int(start),
                                                   return_predecessors=True)
        distances[~np.isfinite(distances)] = -np.inf
        end = int(np.argmax(distances))
        if distances[end] > best_distance:
            best_distance, best_start, best_end = distances[end], int(start), end
            best_predecessors = predecessors
    result = np.zeros_like(skeleton)
    node = best_end
    while node != best_start:
        if node is None or node < 0:
            raise RuntimeError("Could not reconstruct geodesic backbone")
        result[tuple(coords[node])] = True
        node = int(best_predecessors[node])
    result[tuple(coords[best_start])] = True
    return result


def classify_branches(skeleton, spacing, min_side_length_um=2.0, overlap="any"):
    sk, table = skan_table(skeleton, spacing)
    backbone = longest_geodesic_path_mask(skeleton, spacing)
    table = table.copy()
    table["path_id"] = np.arange(len(table))
    table["is_backbone_branch"] = False
    table["is_side_branch"] = False
    degree = compute_skeleton_degree(skeleton)
    backbone_test = backbone if overlap == "any" else backbone & (degree < 3)
    neighboring_backbone = ndi.binary_dilation(backbone, structure=np.ones((3, 3, 3), bool))
    for pid, row in table.iterrows():
        coords = np.round(sk.path_coordinates(pid)).astype(int)
        is_backbone = bool(backbone_test[tuple(coords.T)].any())
        is_side = (not is_backbone and int(row.branch_type) == 1
                   and row.branch_distance >= min_side_length_um
                   and neighboring_backbone[tuple(coords.T)].any())
        table.loc[pid, "is_backbone_branch"] = is_backbone
        table.loc[pid, "is_side_branch"] = is_side
    kept = backbone.copy()
    for pid in table.loc[table.is_side_branch, "path_id"]:
        coords = np.round(sk.path_coordinates(int(pid))).astype(int)
        kept[tuple(coords.T)] = True
    # Like the reference's FINAL mask: exact backbone + accepted side paths,
    # not all full paths marked is_backbone_branch by an intersection.
    return table, backbone, kept


def skeleton_measurements(skeleton, spacing):
    """Final-mask features: Skan paths, reference endpoint voxels, junction regions.

    Junction voxel count is also exported for exact reference comparisons.
    MBI retains the agreed connected-junction-region numerator.
    """
    skeleton = np.asarray(skeleton, bool)
    sk, table = skan_table(skeleton, spacing)
    degree = compute_skeleton_degree(skeleton)
    junctions = skeleton & (degree >= 3)
    junction_count = ndi.label(junctions, structure=np.ones((3, 3, 3)))[1]
    total = float(table.branch_distance.sum()) if len(table) else 0.0
    branches = []
    for pid, row in table.iterrows():
        coords = sk.path_coordinates(pid) * np.asarray(spacing)
        chord = float(np.linalg.norm(coords[-1] - coords[0]))
        closed = int(row.branch_type) == 3 or chord == 0
        branches.append(dict(length_um=float(row.branch_distance), branch_type=int(row.branch_type),
                             closed_loop=closed, euclidean_distance_um=chord,
                             tortuosity=float(row.branch_distance / chord) if not closed else np.nan))
    tortuosities = [b["tortuosity"] for b in branches if np.isfinite(b["tortuosity"])]
    result = dict(skeleton_length_um=total, branch_count=len(branches),
                  branch_point_count=int(junction_count),
                  junction_voxel_count=int(junctions.sum()),
                  endpoint_count=int((skeleton & (degree == 1)).sum()),
                  mean_branch_length_um=float(table.branch_distance.mean()) if len(table) else np.nan,
                  tortuosity=float(np.mean(tortuosities)) if tortuosities else np.nan,
                  mbi_um_inv=junction_count / total if total > 0 else np.nan,
                  skeleton_voxels=int(skeleton.sum()),
                  closed_loop_count=sum(b["closed_loop"] for b in branches),
                  skeleton_components=int(ndi.label(skeleton, structure=np.ones((3, 3, 3)))[1]))
    if skeleton.any():
        graph, _ = skeleton_to_csgraph(skeleton, spacing=spacing)
        components = csgraph.connected_components(graph, directed=False, return_labels=False)
        result['graph_cycle_rank'] = int(graph.nnz // 2 - graph.shape[0] + components)
    else:
        result['graph_cycle_rank'] = 0
    return result, branches


def analyze_skeleton(mask, spacing, min_terminal_length_um=1.0,
                     min_side_length_um=2.0, keep_largest=False, overlap="any", mode="full", options=None):
    """Keep the full skeleton by default; reference backbone selection is opt-in."""
    if mode not in ("full", "reference"):
        raise ValueError("Skeleton mode must be full or reference")
    if overlap not in ("any", "nonjunction"):
        raise ValueError("Backbone overlap must be any or nonjunction")
    # Explicit background padding only; no smoothing, resampling, closing,
    # opening, filling, instance filtering or relabeling of the input object.
    raw, skeleton_source, backend_info = generate_skeleton(mask, spacing, options)
    pruned = keep_largest_component(raw) if keep_largest else raw.copy()
    if min_terminal_length_um > 0:
        pruned = prune_short_terminal_branches(pruned, spacing, min_terminal_length_um,
                                              keep_largest=keep_largest)
    if keep_largest:
        pruned = keep_largest_component(pruned)
    classification, backbone, reference_kept = classify_branches(pruned, spacing, min_side_length_um, overlap)
    kept = pruned.copy() if mode == "full" else reference_kept
    classification["skeleton_mode"] = mode
    features, branches = skeleton_measurements(kept, spacing)
    backbone_features, _ = skeleton_measurements(backbone, spacing)
    backbone_length = backbone_features["skeleton_length_um"]
    side = classification.loc[classification.is_side_branch]
    side_length = float(side.branch_distance.sum()) if len(side) else 0.0
    # Required reference metric: backbone Skan length + selected side path lengths.
    # This may differ from re-summarizing the union mask; export both explicitly.
    features["accepted_mask_skan_length_um"] = features["skeleton_length_um"]
    if mode == "reference":
        features["skeleton_length_um"] = backbone_length + side_length
    features["mbi_um_inv"] = (features["branch_point_count"] / features["skeleton_length_um"]
                              if features["skeleton_length_um"] > 0 else np.nan)
    features.update(backbone_length_um=backbone_length, side_branch_length_um=side_length,
                    n_side_branches=len(side), raw_skeleton_voxels=int(raw.sum()),
                    pruned_skeleton_voxels=int(pruned.sum()), skeleton_mode=mode,
                    skeleton_retained_fraction=float(kept.sum() / raw.sum()) if raw.any() else np.nan)
    features.update(skeleton_method=backend_info['method'],
                    skeleton_smoothing_um=backend_info['smoothing_um'],
                    skeleton_fill_cavities=backend_info['fill_cavities'],
                    skeleton_source_voxels=backend_info['skeleton_source_voxels'],
                    skeleton_source_changed_voxels=backend_info['skeleton_source_changed_voxels'])
    return features, branches, dict(raw=raw, pruned=pruned, backbone=backbone, kept=kept,
                                    classification=classification, skeleton_source=skeleton_source)
