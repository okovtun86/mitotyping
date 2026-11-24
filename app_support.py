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
from mitotyping import read_labels, apply_fragment_policy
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


def selection_key(event):
    points = event.get('selection', {}).get('points', [])
    if not points:
        return None
    data = points[-1].get('customdata', [])
    return str(data[0]) if len(data) else None


def load_object(path, label_id, fraction=.99):
    labels = read_labels(path)
    original = labels == int(label_id)
    slices = ndi.find_objects(original.astype(np.uint8))
    if not slices or slices[0] is None:
        raise ValueError(f'Label {label_id} is absent from {path}')
    bounds = tuple(slice(max(0, s.start - 1), min(n, s.stop + 1))
                   for s, n in zip(slices[0], labels.shape))
    original = original[bounds]
    if original.size > 10_000_000:
        raise ValueError('Object crop exceeds the 10M voxel interactive limit; batch analysis remains available')
    retained, audit = apply_fragment_policy(original, fraction)
    return original, retained, audit


def preview_object(path, label_id, spacing, settings):
    original, mask, audit = load_object(path, label_id, settings.get('min_largest_component_fraction', .99))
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
    return dict(original=original, mask=mask, audit=audit, metrics=metrics, **artifacts)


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
