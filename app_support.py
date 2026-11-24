"""UI-independent data loading, object identity and background-job utilities."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from mitotyping import read_labels, apply_fragment_policy, FEATURES
from skeleton_analysis import analyze_skeleton
from skeleton_options import SkeletonOptions

ROOT = Path(__file__).resolve().parent


def read_results(directory):
    directory = Path(directory).expanduser().resolve()
    frame = pd.read_csv(directory / 'assignments.csv', dtype={'sample_id': str, 'condition': str, 'replicate': str})
    required = {'sample_id', 'label_id', 'path', 'cluster', 'z_um', 'y_um', 'x_um'}
    if required - set(frame):
        raise ValueError(f'Assignments missing columns: {required - set(frame)}')
    if frame.duplicated(['sample_id', 'label_id']).any():
        raise ValueError('Duplicate sample/label identities in assignments')
    frame['object_key'] = frame.index.astype(str)
    metadata_path = directory / 'run_metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
    return frame, metadata


def selection_key(event, trace_keys=None):
    points = event.get('selection', {}).get('points', [])
    if not points:
        return None
    data = points[-1].get('customdata', [])
    if isinstance(data, str):
        return data
    if len(data):
        return str(data[0])
    # Some frontend versions omit customdata from selection payloads. Indices
    # belong to an individual Plotly trace, not the filtered DataFrame as a whole.
    curve = points[-1].get('curve_number', points[-1].get('curveNumber'))
    index = points[-1].get('point_index', points[-1].get('point_number', points[-1].get('pointNumber')))
    try:
        if trace_keys is not None and curve is not None and index is not None and int(curve) >= 0 and int(index) >= 0:
            return str(trace_keys[int(curve)][int(index)])
    except (IndexError, ValueError, TypeError):
        pass
    return None


def update_plot_selection(state, event, trace_keys=None):
    """Run as the chart's on_select callback, before widgets are instantiated."""
    key = selection_key(event, trace_keys)
    if key is not None:
        state['object_choice'] = key
    return key


def plot_axis_options(frame):
    pcs = sorted([c for c in frame if c.startswith('PC') and c[2:].isdigit()], key=lambda c:int(c[2:]))
    return pcs + [c for c in ('UMAP1','UMAP2') if c in frame] + [c for c in FEATURES if c in frame]


def load_object(path, label_id, fraction=.99):
    labels = read_labels(path)
    original = labels == int(label_id)
    slices = ndi.find_objects(original.astype(np.uint8))
    if not slices or slices[0] is None:
        raise ValueError(f'Label {label_id} is absent from {path}')
    bounds = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1))
                   for s, n in zip(slices[0], labels.shape))
    original = original[bounds]
    retained, audit = apply_fragment_policy(original, fraction)
    original_shape = list(original.shape)
    # Clean at full resolution first, then recrop. A remote discarded speck must
    # not force a huge interactive crop. Keep the two displayed masks registered.
    box = ndi.find_objects(retained.astype(np.uint8))[0]
    kept_bounds = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1)) for s,n in zip(box, retained.shape))
    cropped_original = original[kept_bounds]
    audit.update(original_crop_shape_zyx=original_shape,
                 original_display_clipped_voxels=int(original.sum() - cropped_original.sum()),
                 retained_crop_shape_zyx=list(retained[kept_bounds].shape),
                 crop_origin_zyx=[int(a.start + b.start) for a,b in zip(bounds, kept_bounds)])
    # Copy crops to release the large parent label/bounding-box arrays.
    return cropped_original.copy(), retained[kept_bounds].copy(), audit


def preview_factor(shape, budget):
    """Smallest integer factor whose block-pooled output fits the voxel budget."""
    if budget < 1:
        raise ValueError('Preview voxel budget must be positive')
    low, high = 1, max(shape)
    while low < high:
        middle = (low + high) // 2
        size = int(np.prod([(int(n) + middle - 1) // middle for n in shape]))
        if size <= budget:
            high = middle
        else:
            low = middle + 1
    return low


def pool_preview(mask, factor):
    """Any-occupied-voxel blocks retain thin structures; display is approximate.

    Process Z slabs to avoid a padded full-volume copy. Partial edge blocks are
    represented by full coarse voxels, another reason to avoid measuring this mask.
    """
    if factor == 1:
        return mask
    shape = tuple((n + factor - 1) // factor for n in mask.shape)
    output = np.zeros(shape, bool)
    y = np.arange(0, mask.shape[1], factor)
    x = np.arange(0, mask.shape[2], factor)
    for z in range(shape[0]):
        plane = mask[z*factor:min((z+1)*factor,mask.shape[0])].any(axis=0)
        output[z] = np.logical_or.reduceat(np.logical_or.reduceat(plane, y, axis=0), x, axis=1)
    return output


def preview_object(path, label_id, spacing, settings):
    original, mask, audit = load_object(path, label_id, settings.get('min_largest_component_fraction', .99))
    original_spacing = np.asarray(spacing, dtype=float)
    budget = int(settings.get('_preview_max_voxels', 2_000_000))
    factor = preview_factor(mask.shape, budget)
    native_shape = list(mask.shape)
    original, mask = pool_preview(original, factor), pool_preview(mask, factor)
    spacing = tuple(original_spacing * factor)
    options = SkeletonOptions(method=settings.get('skeleton_method', 'lee'),
        smoothing_um=settings.get('skeleton_smoothing_um', 0.),
        fill_cavities=settings.get('skeleton_fill_cavities', False),
        teasar_scale=settings.get('teasar_scale', 1.5), teasar_const_um=settings.get('teasar_const_um', .05))
    metrics, _, artifacts = analyze_skeleton(mask, spacing,
        min_terminal_length_um=settings.get('min_terminal_length', 1.),
        min_side_length_um=settings.get('min_side_length', 2.),
        keep_largest=settings.get('keep_largest_skeleton_component', False),
        overlap=settings.get('backbone_overlap', 'any'), mode=settings.get('skeleton_mode', 'full'),
        options=options)
    return dict(original=original, mask=mask, audit=audit, metrics=metrics,
                preview_info=dict(approximate=factor > 1, downsample_factor=factor,
                    original_spacing_um=original_spacing.tolist(), display_spacing_um=list(spacing),
                    full_resolution_crop_shape_zyx=native_shape, display_shape_zyx=list(mask.shape),
                    voxel_budget=budget), **artifacts)


def build_command(settings):
    command = [sys.executable, '-u', str(ROOT / 'mitotyping.py')]
    if settings['source_type'] == 'manifest':
        source = Path(settings['source']).expanduser().resolve()
        command.extend(['--manifest', str(source)])
    else:
        source = Path(settings['source']).expanduser().resolve()
        command.extend(['--input', str(source), '--spacing', *map(str, settings['spacing']),
                        '--condition', settings['condition'], '--replicate', settings['replicate']])
    if not source.is_file():
        raise ValueError(f'Input not found: {source}')
    output = Path(settings['output']).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Output directory must be new or empty')
    for key in ('skeleton_method', 'skeleton_mode', 'skeleton_smoothing_um', 'min_terminal_length',
                'min_side_length', 'min_largest_component_fraction', 'min_voxels', 'teasar_scale',
                'teasar_const_um', 'min_cluster_size', 'min_samples', 'pca_variance', 'transform',
                'correlation_threshold', 'cluster_space', 'umap_neighbors', 'seed'):
        if key in settings:
            command.extend(['--' + key.replace('_', '-'), str(settings[key])])
    for flag in ('skeleton_fill_cavities', 'keep_largest_skeleton_component', 'include_border', 'save_skeletons', 'skip_umap'):
        if settings.get(flag):
            command.append('--' + flag.replace('_', '-'))
    if settings.get('model_features'):
        if {'sphericity', 'mci'} <= set(settings['model_features']):
            raise ValueError('Choose either sphericity or MCI for modeling')
        command.extend(['--model-features', ','.join(settings['model_features'])])
    command.extend(['--output', str(output)])
    return command


def start_job(settings):
    command = build_command(settings)
    directory = ROOT / '.app_jobs' / uuid.uuid4().hex
    directory.mkdir(parents=True)
    state = dict(status='queued', command=command, settings=settings,
                 created_utc=datetime.now(timezone.utc).isoformat(), output=str(Path(settings['output']).resolve()))
    path = directory / 'job.json'
    path.write_text(json.dumps(state, indent=2), encoding='utf-8')
    with (directory / 'launcher.log').open('w', encoding='utf-8') as stream:
        kwargs = dict(cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if sys.platform == 'win32':
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
        process = subprocess.Popen([sys.executable, str(ROOT / 'app_worker.py'), str(path)], **kwargs)
    return path, process.pid
