import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import tifffile
from skimage.morphology import skeletonize
from skeleton_options import SkeletonOptions, generate_skeleton
from mitotyping import measure_object
from app_support import selection_key, preview_object, build_command, read_results


class AppBackendTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((15, 19, 41), bool)
        self.mask[4:11, 6:13, 4:37] = True
        self.spacing = (.2, .1, .05)

    def test_native_lee_is_unchanged_and_input_not_mutated(self):
        original = self.mask.copy()
        raw, source, info = generate_skeleton(self.mask, self.spacing)
        expected = skeletonize(np.pad(self.mask, 1), method='lee')[1:-1, 1:-1, 1:-1]
        np.testing.assert_array_equal(raw, expected)
        np.testing.assert_array_equal(source, original)
        np.testing.assert_array_equal(self.mask, original)
        self.assertEqual(info['skeleton_source_changed_voxels'], 0)

    def test_cavity_filling_only_changes_skeleton_source_not_morphometry(self):
        mask = self.mask.copy()
        mask[7, 9, 15] = False
        original = mask.copy()
        _, source, info = generate_skeleton(mask, self.spacing, SkeletonOptions(fill_cavities=True))
        self.assertTrue(source[7, 9, 15])
        self.assertEqual(info['skeleton_source_changed_voxels'], 1)
        baseline, _ = measure_object(mask, self.spacing, min_terminal_length_um=0)
        filled, _ = measure_object(mask, self.spacing, min_terminal_length_um=0,
                                   skeleton_options=SkeletonOptions(fill_cavities=True))
        for key in ('volume_um3','surface_area_um2','sphericity','mci','elongation','flatness','feret_max_um'):
            self.assertEqual(baseline[key], filled[key])
        np.testing.assert_array_equal(mask, original)

    @unittest.skipUnless(importlib.util.find_spec('kimimaro'), 'Kimimaro not installed')
    def test_teasar_is_nonempty_inside_mask_and_respects_axis_calibration(self):
        raw, source, _ = generate_skeleton(self.mask, self.spacing, SkeletonOptions(method='teasar'))
        self.assertTrue(raw.any())
        self.assertTrue(np.all(~raw | source))
        extent = np.ptp(np.argwhere(raw) * np.array(self.spacing), axis=0)
        self.assertGreater(extent[2], .8)
        self.assertGreater(extent[2], 1.3)
        self.assertLessEqual(extent[0], 1.2 + 1e-10)
        result, _ = measure_object(self.mask, self.spacing, min_terminal_length_um=0,
                                   skeleton_options=SkeletonOptions(method='teasar'))
        self.assertEqual(result['skeleton_method'], 'teasar')
        self.assertGreater(result['skeleton_length_um'], .8)

    def test_click_mapping_uses_identity_not_trace_local_index(self):
        event = {'selection': {'points': [{'point_index':0, 'curve_number':2, 'customdata':['47']}]}}
        self.assertEqual(selection_key(event), '47')
        self.assertIsNone(selection_key({'selection':{'points':[]}}))

    def test_multi_instance_preview_selects_only_requested_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'mask.tif'
            labels = self.mask.astype(np.uint16) * 19
            labels[1, 1, 1] = 27
            tifffile.imwrite(path, labels, photometric='minisblack', metadata={'axes':'ZYX'})
            preview = preview_object(str(path), 19, self.spacing, {'min_terminal_length':0})
            self.assertEqual(preview['audit']['original_voxel_count'], int(self.mask.sum()))
            self.assertTrue(preview['kept'].any())
            with self.assertRaises(ValueError):
                preview_object(str(path), 123, self.spacing, {})
            settings = dict(source_type='tiff', source=str(path), spacing=list(self.spacing),
                            condition='control', replicate='1', output=str(Path(directory)/'new'),
                            skeleton_method='teasar', model_features=['volume_um3','elongation'])
            command = build_command(settings)
            self.assertIn('--skeleton-method', command)
            self.assertIn('teasar', command)
            self.assertIn('--spacing', command)
            settings['model_features'] = ['mci','sphericity']
            with self.assertRaises(ValueError):
                build_command(settings)


if __name__ == '__main__':
    unittest.main()
