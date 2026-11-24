"""Synthetic checks: python -m unittest -v test_mitotyping.py"""
import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from mitotyping import (FEATURES, analyze, extract, load_manifest, measure_object,
                        read_labels, skeleton_measurements, apply_fragment_policy)
from skeleton_analysis import (analyze_skeleton, classify_branches,
                               compute_skeleton_degree, prune_short_terminal_branches)
from skimage.morphology import skeletonize


class MorphometryTests(unittest.TestCase):
    def test_fragment_policy_threshold_and_total_fragment_volume(self):
        mask = np.zeros((8, 8, 20), bool)
        mask[2:5, 2:5, 2:13] = True  # exactly 99 voxels
        mask[0, 0, 0] = True
        original = mask.copy()
        retained, info = apply_fragment_policy(mask)
        self.assertTrue(info['minor_fragments_removed'])
        self.assertEqual(info['original_voxel_count'], 100)
        self.assertEqual(info['retained_voxel_count'], 99)
        self.assertAlmostEqual(info['largest_component_fraction'], .99)
        self.assertAlmostEqual(info['removed_volume_fraction'], .01)
        self.assertEqual(info['retained_component_count'], 1)
        np.testing.assert_array_equal(mask, original)
        strict, strict_info = apply_fragment_policy(mask, 1.0)
        self.assertFalse(strict_info['minor_fragments_removed'])
        np.testing.assert_array_equal(strict, original)
        # Two detached single voxels together exceed 1%; evaluate their total.
        mask[7, 7, 19] = True
        rejected, info = apply_fragment_policy(mask)
        self.assertFalse(info['minor_fragments_removed'])
        self.assertEqual(info['removed_voxel_count'], 0)
        self.assertEqual(info['retained_component_count'], 3)
        np.testing.assert_array_equal(rejected, mask)
        connected = np.zeros((3, 3, 3), bool)
        connected[0, 0, 0] = connected[1, 1, 1] = True  # 26-connected
        retained, info = apply_fragment_policy(connected)
        self.assertEqual(info['component_count'], 1)
        self.assertFalse(info['minor_fragments_removed'])
        np.testing.assert_array_equal(retained, connected)

    def test_fragment_rescue_applies_to_all_features_and_skeleton_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            labels = np.zeros((32, 32, 32), np.uint32)
            labels[3:6, 3:6, 3:14] = 11  # 99-voxel main object
            labels[0, 0, 0] = 11  # border artifact must not exclude retained object
            labels[3:5, 18:25, 3:10] = 12  # 98 voxels
            labels[15, 25, 25:27] = 12  # 2% fragment: do not rescue
            path = out / 'labels.tif'
            tifffile.imwrite(path, labels, metadata={'axes': 'ZYX'}, photometric='minisblack')
            manifest = pd.DataFrame([dict(path=str(path), sample_id='one', condition='control',
                                          replicate='1', z_um=.2, y_um=.1, x_um=.1)])
            args = argparse.Namespace(min_voxels=10, include_border=False, save_skeletons=True)
            measured = extract(manifest, args, out).set_index('label_id')
            rescued = measured.loc[11]
            self.assertTrue(rescued.qc_eligible)
            self.assertIn('minor_fragments_removed', rescued.qc_flags)
            self.assertNotIn('disconnected_label', rescued.qc_flags)
            self.assertEqual(rescued.component_count, 2)
            self.assertEqual(rescued.retained_component_count, 1)
            self.assertEqual(rescued.voxel_count, 99)
            self.assertEqual(rescued.original_voxel_count, 100)
            self.assertTrue(rescued.original_touches_border)
            self.assertFalse(rescued.touches_border)
            clean = np.zeros(labels.shape, bool)
            clean[3:6, 3:6, 3:14] = True
            expected, _ = measure_object(clean[3:6, 3:6, 3:14], [.2, .1, .1])
            np.testing.assert_allclose(rescued[FEATURES].to_numpy(dtype=float),
                                       [expected[f] for f in FEATURES], equal_nan=True)
            rejected = measured.loc[12]
            self.assertFalse(rejected.qc_eligible)
            self.assertIn('disconnected_label', rejected.qc_flags)
            self.assertEqual(rejected.retained_voxel_count, 100)
            self.assertEqual(rejected.removed_volume_fraction, 0)
            for stage in ('raw', 'pruned', 'backbone', 'kept'):
                volume = tifffile.imread(out / 'skeletons' / 'sample_0000' / f'{stage}_labels.tif')
                self.assertFalse(np.any((volume == 11) & ~clean))
            np.testing.assert_array_equal(tifffile.imread(path), labels)

    def test_straight_branch_and_physical_scaling(self):
        skeleton = np.zeros((7, 7, 7), bool)
        skeleton[1:6, 3, 3] = True
        result, branches = skeleton_measurements(skeleton, [.3, .1, .1])
        self.assertAlmostEqual(result['skeleton_length_um'], 1.2)
        self.assertEqual(result['branch_count'], 1)
        self.assertEqual(result['endpoint_count'], 2)
        self.assertEqual(result['branch_point_count'], 0)
        self.assertAlmostEqual(result['tortuosity'], 1)
        self.assertEqual(result['mbi_um_inv'], 0)

    def test_skan_junction_and_reference_voxel_counts(self):
        skeleton = np.zeros((9, 9, 9), bool)
        skeleton[4, 4, 1:8] = True
        skeleton[4, 1:5, 4] = True
        result, branches = skeleton_measurements(skeleton, [1, 1, 1])
        self.assertEqual(result['branch_point_count'], 1)
        self.assertEqual(result['endpoint_count'], 3)
        self.assertEqual(result['branch_count'], 3)
        self.assertAlmostEqual(result['skeleton_length_um'], 9)
        self.assertAlmostEqual(result['mbi_um_inv'], 1 / 9)
        self.assertGreater(result['junction_voxel_count'], result['branch_point_count'])

    def test_loop_and_point_have_undefined_tortuosity(self):
        skeleton = np.zeros((3, 9, 9), bool)
        # A diamond has no diagonal shortcut triangles in the 26-neighbor
        # Skan graph, unlike an axis-aligned square's digital corners.
        y, x = np.indices((9, 9))
        skeleton[1] = np.abs(y - 4) + np.abs(x - 4) == 3
        result, _ = skeleton_measurements(skeleton, [1, 1, 1])
        self.assertEqual(result['branch_count'], 1)
        self.assertEqual(result['closed_loop_count'], 1)
        self.assertEqual(result['endpoint_count'], 0)
        self.assertAlmostEqual(result['skeleton_length_um'], 12 * np.sqrt(2))
        self.assertTrue(np.isnan(result['tortuosity']))
        point = np.ones((1, 1, 1), bool)
        result, _ = skeleton_measurements(point, [1, 1, 1])
        self.assertEqual(result['skeleton_length_um'], 0)
        self.assertTrue(np.isnan(result['mbi_um_inv']))

    def test_three_voxel_cycle_skan_pointer_regression(self):
        # Terminal pruning can leave precisely this cycle (observed in label 9
        # of the muscle TIFF). Skan 0.13.1 cannot allocate its path pointers.
        skeleton = np.zeros((3, 5, 5), bool)
        skeleton[1, 1, 1] = skeleton[1, 1, 2] = skeleton[1, 2, 1] = True
        for spacing in ([1, 1, 1], [.018, .018, .018], [.4, .2, .1]):
            with self.subTest(spacing=spacing):
                result, branches = skeleton_measurements(skeleton, spacing)
                expected = spacing[1] + spacing[2] + np.hypot(spacing[1], spacing[2])
                self.assertAlmostEqual(result['skeleton_length_um'], expected)
                self.assertEqual(result['branch_count'], 1)
                self.assertEqual(result['closed_loop_count'], 1)
                self.assertTrue(np.isnan(result['tortuosity']))
                self.assertEqual(branches[0]['branch_type'], 3)
                np.testing.assert_array_equal(
                    prune_short_terminal_branches(skeleton, spacing), skeleton)

    def test_sphere_identity_and_scaling(self):
        grid = np.indices((25, 25, 25)) - 12
        mask = (grid ** 2).sum(axis=0) <= 9 ** 2
        small, _ = measure_object(mask, [.1, .1, .1])
        large, _ = measure_object(mask, [.2, .2, .2])
        self.assertAlmostEqual(small['mci'], small['sphericity'] ** -3)
        self.assertAlmostEqual(large['volume_um3'] / small['volume_um3'], 8)
        self.assertAlmostEqual(large['surface_area_um2'] / small['surface_area_um2'], 4)
        self.assertAlmostEqual(large['feret_max_um'] / small['feret_max_um'], 2)
        self.assertAlmostEqual(small['elongation'], 1)
        self.assertAlmostEqual(small['flatness'], 1)
        self.assertGreater(small['sphericity'], .85)
        self.assertLess(abs(small['volume_um3'] - 4 * np.pi * .9 ** 3 / 3), .15)

    def test_sparse_ids_disconnected_and_border_qc(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            labels = np.zeros((20, 20, 20), np.uint32)
            labels[3:6, 3:6, 3:6] = 4_000_000_000
            labels[0:3, 9:12, 9:12] = 2
            labels[10:13, 2:5, 2:5] = 7
            labels[15:18, 15:18, 15:18] = 7
            path = out / 'labels.tif'
            tifffile.imwrite(path, labels, metadata={'axes': 'ZYX'}, photometric='minisblack')
            frame = pd.DataFrame([dict(path=str(path), sample_id='one', condition='control',
                                       replicate='1', z_um=.2, y_um=.1, x_um=.1)])
            args = argparse.Namespace(min_voxels=10, include_border=False, save_skeletons=True)
            measured = extract(frame, args, out).set_index('label_id')
            self.assertEqual(len(measured), 3)
            self.assertTrue(measured.loc[4_000_000_000, 'qc_eligible'])
            self.assertFalse(measured.loc[2, 'qc_eligible'])
            self.assertFalse(measured.loc[7, 'qc_eligible'])
            self.assertEqual(measured.loc[7, 'component_count'], 2)
            raw = tifffile.imread(out / 'skeletons' / 'sample_0000' / 'raw_labels.tif')
            self.assertEqual(raw.shape, labels.shape)
            self.assertIn(4_000_000_000, np.unique(raw))
            self.assertTrue(np.all((raw == 0) | (raw == labels)))
            self.assertTrue((out / 'branch_classification.csv').exists())

    def test_native_thinning_without_mask_preprocessing(self):
        mask = np.zeros((15, 15, 25), bool)
        mask[5:10, 5:10, 3:22] = True
        mask[7, 7, 9:12] = False  # leave the supplied internal hole intact
        original = mask.copy()
        _, _, artifacts = analyze_skeleton(mask, [.5, .2, .1], min_terminal_length_um=0)
        expected = skeletonize(np.pad(mask, 1), method='lee')[1:-1, 1:-1, 1:-1]
        np.testing.assert_array_equal(artifacts['raw'], expected)
        np.testing.assert_array_equal(mask, original)
        self.assertEqual(artifacts['raw'].shape, mask.shape)

    def test_terminal_pruning_preserves_junction_voxels(self):
        skeleton = np.zeros((5, 31, 41), bool)
        skeleton[2, 20, 3:38] = True
        skeleton[2, 16:21, 20] = True
        degree = compute_skeleton_degree(skeleton)
        pruned = prune_short_terminal_branches(skeleton, [.2, .2, .2], 1.0)
        self.assertFalse(pruned[2, 16, 20])
        self.assertTrue(np.all(pruned[skeleton & (degree >= 3)]))
        self.assertTrue(np.all(~pruned | skeleton))

    def test_reference_overlap_and_explicit_nonjunction_alternative(self):
        skeleton = np.zeros((5, 31, 41), bool)
        skeleton[2, 20, 3:38] = True
        skeleton[2, 10:21, 20] = True
        reference, _, _ = classify_branches(skeleton, [.2, .2, .2], 1.0, 'any')
        alternative, _, _ = classify_branches(skeleton, [.2, .2, .2], 1.0, 'nonjunction')
        self.assertEqual(int(reference.is_side_branch.sum()), 0)
        self.assertEqual(int(alternative.is_side_branch.sum()), 1)
        features, branches, _ = analyze_skeleton(skeleton, [.2, .2, .2], 0, 1, overlap='nonjunction', mode='reference')
        self.assertEqual(features['n_side_branches'], 1)
        self.assertAlmostEqual(features['skeleton_length_um'],
                               features['backbone_length_um'] + features['side_branch_length_um'])
        self.assertAlmostEqual(features['accepted_mask_skan_length_um'], sum(b['length_um'] for b in branches))
        self.assertAlmostEqual(features['mbi_um_inv'],
                               features['branch_point_count'] / features['skeleton_length_um'])

    def test_full_mode_preserves_short_sides_and_uses_the_saved_mask(self):
        skeleton = np.zeros((5, 31, 41), bool)
        skeleton[2, 20, 3:38] = True
        skeleton[2, 12:21, 20] = True
        # At 15 nm/voxel every branch is below the old 1/2 um thresholds.
        features, branches, artifacts = analyze_skeleton(skeleton, [.015] * 3, 0)
        np.testing.assert_array_equal(artifacts['kept'], artifacts['raw'])
        np.testing.assert_array_equal(artifacts['pruned'], artifacts['raw'])
        self.assertEqual(features['skeleton_retained_fraction'], 1)
        expected, _ = skeleton_measurements(artifacts['kept'], [.015] * 3)
        for key in ('skeleton_length_um', 'branch_count', 'branch_point_count',
                    'endpoint_count', 'mean_branch_length_um', 'tortuosity', 'mbi_um_inv'):
            np.testing.assert_allclose(features[key], expected[key], equal_nan=True)
        self.assertAlmostEqual(features['skeleton_length_um'], sum(b['length_um'] for b in branches))
        _, _, trimmed = analyze_skeleton(skeleton, [.015] * 3, 1, mode='reference')
        self.assertLess(trimmed['kept'].sum(), artifacts['kept'].sum())

    def test_default_kept_equals_pruned_after_terminal_pruning(self):
        mask = np.zeros((5, 31, 41), bool)
        mask[2, 20, 3:38] = True
        mask[2, 10:21, 20] = True
        mask[2, 20:24, 30] = True
        features, _, artifacts = analyze_skeleton(mask, [.2] * 3)
        np.testing.assert_array_equal(artifacts['kept'], artifacts['pruned'])
        self.assertLess(artifacts['pruned'].sum(), artifacts['raw'].sum())
        expected, _ = skeleton_measurements(artifacts['pruned'], [.2] * 3)
        self.assertAlmostEqual(features['skeleton_length_um'], expected['skeleton_length_um'])
        self.assertEqual(features['branch_count'], expected['branch_count'])

    def test_full_mode_preserves_diagonal_loop_despite_backbone_fallback(self):
        mask = np.zeros((5, 15, 15), bool)
        y, x = np.indices((15, 15))
        mask[2] = np.abs(y - 7) + np.abs(x - 7) == 5
        features, _, artifacts = analyze_skeleton(mask, [.015] * 3)
        np.testing.assert_array_equal(artifacts['kept'], artifacts['raw'])
        self.assertEqual(features['closed_loop_count'], 1)
        self.assertTrue(np.isnan(features['tortuosity']))

    def test_reject_invalid_tiff(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.tif'
            tifffile.imwrite(path, np.zeros((4, 5, 6), np.float32), metadata={'axes': 'ZYX'},
                             photometric='minisblack')
            with self.assertRaises(ValueError):
                read_labels(path)

    def test_analysis_end_to_end(self):
        rng = np.random.default_rng(42)
        n = 80
        frame = pd.DataFrame({f: rng.lognormal(0, .25, n) for f in FEATURES})
        frame['volume_um3'] = np.r_[rng.uniform(.1, .3, 40), rng.uniform(8, 12, 40)]
        frame['sphericity'] = rng.uniform(.5, .95, n)
        frame['mci'] = frame.sphericity ** -3
        frame['sample_id'] = np.repeat(['c1', 'c2', 't1', 't2'], 20)
        frame['condition'] = np.repeat(['control', 'treated'], 40)
        frame['replicate'] = np.tile(np.repeat(['1', '2'], 20), 2)
        frame['label_id'] = np.tile(np.arange(1, 21), 4)
        frame['qc_eligible'] = True
        args = argparse.Namespace(seed=42, model_features=None, transform='log1p',
                                  correlation_threshold=.95, pca_variance=.95,
                                  cluster_space='pca', min_cluster_size=10, min_samples=3,
                                  skip_umap=False, umap_neighbors=10)
        manifest = frame[['sample_id', 'condition', 'replicate']].drop_duplicates()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            metadata = analyze(frame, manifest, args, out)
            self.assertEqual(metadata['status'], 'complete')
            assignments = pd.read_csv(out / 'assignments.csv')
            self.assertTrue(assignments[['UMAP1', 'UMAP2', 'PC1']].notna().all().all())
            counts = pd.read_csv(out / 'cluster_frequencies_by_sample.csv')
            np.testing.assert_allclose(counts.groupby('sample_id').percent.sum(), 100)
            self.assertNotIn('mci', metadata['retained_features'])

    def test_all_qc_excluded_still_exports_assignments(self):
        frame = pd.DataFrame([{**{f: 1.0 for f in FEATURES}, 'sample_id': 'a',
                               'condition': 'c', 'replicate': '1', 'qc_eligible': False}])
        manifest = frame[['sample_id', 'condition', 'replicate']]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            result = analyze(frame, manifest, argparse.Namespace(seed=42), out)
            self.assertEqual(result['status'], 'No QC-eligible objects')
            self.assertTrue((out / 'assignments.csv').exists())


if __name__ == '__main__':
    unittest.main()
