import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import tifffile
from skimage.morphology import skeletonize
from skeleton_options import SkeletonOptions, generate_skeleton
from mitotyping import measure_object
from app_support import (selection_key, preview_object, build_command, read_results, load_object,
                         update_plot_selection, plot_axis_options, preview_factor, pool_preview)


class AppBackendTests(unittest.TestCase):
    def test_selection_callback_trace_fallback_and_reselect_same_point(self):
        state = {'object_choice':'9'}
        traces = [['0','2'],['1','47']]
        event = {'selection':{'points':[{'curve_number':1,'point_index':1}]}}
        self.assertEqual(update_plot_selection(state,event,traces),'47')
        self.assertEqual(state['object_choice'],'47')
        state['object_choice'] = '9'
        update_plot_selection(state,event,traces)
        self.assertEqual(state['object_choice'],'47')
        update_plot_selection(state,{'selection':{'points':[]}},traces)
        self.assertEqual(state['object_choice'],'47')
        self.assertEqual(selection_key({'selection':{'points':[{'customdata':'123'}]}}),'123')

    def test_features_are_axes_even_when_embeddings_exist(self):
        frame = pd.DataFrame(columns=['PC10','UMAP2','volume_um3','PC2','PC1','sphericity'])
        self.assertEqual(plot_axis_options(frame), ['PC1','PC2','PC10','UMAP2','volume_um3','sphericity'])

    def test_remote_artifact_is_removed_before_preview_size_decision(self):
        labels = np.zeros((225,225,225),np.uint8)
        labels[2:7,2:7,2:11] = 1
        labels[224,224,224] = 1
        with patch('app_support.read_labels',return_value=labels):
            original, retained, audit = load_object('mock.tif',1)
            self.assertGreater(np.prod(audit['original_crop_shape_zyx']),10_000_000)
            self.assertEqual(retained.shape,(7,7,11))
            self.assertEqual(audit['original_voxel_count'],226)
            self.assertEqual(audit['retained_voxel_count'],225)
            self.assertEqual(audit['original_display_clipped_voxels'],1)
            preview = preview_object('mock.tif',1,(.02,.02,.02),{'min_terminal_length':0})
            self.assertEqual(preview['preview_info']['downsample_factor'],1)
            self.assertFalse(preview['preview_info']['approximate'])

    def test_large_preview_is_bounded_and_calibrated_without_changing_source(self):
        z,y,x = np.indices((71,65,83))
        labels = (((z-35)/31)**2+((y-32)/28)**2+((x-41)/37)**2<=1).astype(np.uint8)
        original = labels.copy()
        with patch('app_support.read_labels',return_value=labels):
            preview = preview_object('mock.tif',1,(.04,.02,.02),
                {'min_terminal_length':0,'_preview_max_voxels':1000})
        info = preview['preview_info']
        self.assertTrue(info['approximate'])
        self.assertLessEqual(preview['mask'].size,1000)
        np.testing.assert_allclose(info['display_spacing_um'],np.array([.04,.02,.02])*info['downsample_factor'])
        self.assertEqual(preview['audit']['retained_voxel_count'],int(labels.sum()))
        np.testing.assert_array_equal(labels,original)
        factor = preview_factor((1,3,1000),50)
        self.assertLessEqual(np.prod([(n+factor-1)//factor for n in (1,3,1000)]),50)
        thin = np.zeros((5,5,9),bool)
        thin[2,2,:] = True
        pooled = pool_preview(thin,3)
        self.assertTrue(pooled.any())
        self.assertEqual(int(pooled.sum()),3)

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
