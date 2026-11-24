"""Compare native-grid skeleton results with the collaborator's original snippet.

Usage: python validate_reference_alignment.py "path/to/Pasted text.txt"
The supplied Python file is executed with __name__ != '__main__'. Only run this
against a trusted copy of the collaborator's snippet. Mask preprocessing is
disabled for comparison, as requested. No source paths are hard-coded.
"""
import argparse
import runpy
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skeleton_analysis import analyze_skeleton


def validate(path):
    reference = runpy.run_path(path, run_name="reference_snippet")
    # run_path returns a dict; function __globals__ is the live execution namespace.
    namespace = reference["measure_one_mito"].__globals__
    namespace.update(APPLY_BINARY_OPENING=False, APPLY_BINARY_CLOSING=False,
                     FILL_HOLES=False, KEEP_LARGEST_SKELETON_COMPONENT=False,
                     skeletonize_3d=lambda mask: skeletonize(mask, method="lee"))
    shape = (41, 41, 41)
    straight = np.zeros(shape, bool)
    straight[20, 20, 5:36] = True
    tee = straight.copy()
    tee[20, 10:21, 20] = True
    short_tip = straight.copy()
    short_tip[20, 17:21, 20] = True
    ring = np.zeros(shape, bool)
    ring[20, 10, 10:31] = ring[20, 30, 10:31] = True
    ring[20, 10:31, 10] = ring[20, 10:31, 30] = True
    disconnected = straight.copy()
    disconnected[5, 5, 5:16] = True
    checked = 0
    for name, line in [("straight", straight), ("tee", tee), ("short_tip", short_tip),
                       ("ring", ring), ("disconnected", disconnected)]:
        # Test both already-thin and finite-thickness objects.
        for dilate in (False, True):
            mask = ndi.binary_dilation(line, iterations=1) if dilate else line
            for spacing in ((.17, .17, .17), (.4, .17, .1)):
                actual, _, artifacts = analyze_skeleton(mask, spacing, 1.0, mode="reference")
                raw, pruned = namespace["skeletonize_mask"](mask, spacing)
                np.testing.assert_array_equal(artifacts["raw"], raw)
                np.testing.assert_array_equal(artifacts["pruned"], pruned)
                expected, _, kept, backbone = namespace["measure_one_mito"](mask, 1, spacing)
                if expected is None:
                    assert actual["skeleton_length_um"] == 0
                else:
                    for current, old in [("skeleton_length_um", "TotalSkeletonLength_um"),
                                         ("backbone_length_um", "backbone_length_um"),
                                         ("side_branch_length_um", "side_branch_length_um"),
                                         ("n_side_branches", "n_side_branches"),
                                         ("endpoint_count", "EndpointCount"),
                                         ("junction_voxel_count", "JunctionVoxelCount")]:
                        np.testing.assert_allclose(actual[current], expected[old],
                                                   err_msg=f"{name}, thick={dilate}, spacing={spacing}, {current}")
                    np.testing.assert_array_equal(artifacts["kept"], kept.astype(bool))
                    np.testing.assert_array_equal(artifacts["backbone"], backbone.astype(bool))
                checked += 1
    print(f"Passed {checked} reference comparisons: raw/pruned/kept/backbone masks and skeleton metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="Trusted original Python snippet file")
    validate(parser.parse_args().reference)
