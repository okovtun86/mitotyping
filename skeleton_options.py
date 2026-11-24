"""Selectable 3D skeleton backends and explicit skeleton-only mask conditioning."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy import ndimage as ndi
from skimage.draw import line_nd
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class SkeletonOptions:
    method: str = 'lee'
    smoothing_um: float = 0.0
    fill_cavities: bool = False
    teasar_scale: float = 1.5
    teasar_const_um: float = .05

    def validate(self):
        if self.method not in ('lee', 'teasar'):
            raise ValueError('Skeleton method must be lee or teasar')
        if any(not np.isfinite(v) or v < 0 for v in (self.smoothing_um, self.teasar_const_um)):
            raise ValueError('Smoothing and TEASAR constant must be finite and nonnegative')
        if not np.isfinite(self.teasar_scale) or self.teasar_scale <= 0:
            raise ValueError('TEASAR scale must be finite and positive')
        return self


def generate_skeleton(mask, spacing, options=None):
    options = (options or SkeletonOptions()).validate()
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Spacing must be finite positive ZYX micrometers')
    source = np.asarray(mask, bool).copy()
    if options.smoothing_um > 0:
        source = ndi.gaussian_filter(source.astype(np.float32), options.smoothing_um / spacing,
                                     mode='constant', cval=0) >= .5
    if options.fill_cavities:
        source = ndi.binary_fill_holes(source)
    padded = np.pad(source, 1)
    if options.method == 'lee':
        raw = skeletonize(padded, method='lee')[1:-1, 1:-1, 1:-1]
    else:
        try:
            import kimimaro
        except ImportError as error:
            raise ValueError('TEASAR requires kimimaro: install requirements-app.txt') from error
        # Kimimaro's spatial axes follow the supplied array. ZYX input therefore
        # uses ZYX anisotropy and yields physical ZYX vertex coordinates in nm.
        raw_padded = np.zeros_like(padded)
        if padded.any():
            trees = kimimaro.skeletonize(padded.astype(np.uint32),
                anisotropy=tuple(spacing * 1000), dust_threshold=0, parallel=1, progress=False,
                fix_branching=True, fix_borders=False,
                teasar_params={'scale': options.teasar_scale, 'const': options.teasar_const_um * 1000,
                               'pdrf_exponent': 4, 'pdrf_scale': 100000,
                               'soma_detection_threshold': 1e9, 'soma_acceptance_threshold': 1e9})
            for tree in trees.values():
                coords = np.rint(tree.vertices / (spacing * 1000)).astype(int)
                coords = np.clip(coords, 0, np.array(padded.shape) - 1)
                if len(coords):
                    raw_padded[tuple(coords.T)] = True
                for u, v in tree.edges:
                    raw_padded[line_nd(coords[int(u)], coords[int(v)], endpoint=True)] = True
        # All downstream features continue to use the voxel/Skan representation.
        # Rasterization can create digital adjacency cycles: no tree guarantee.
        raw = (raw_padded & padded)[1:-1, 1:-1, 1:-1]
    return raw, source, {**asdict(options), 'skeleton_source_voxels': int(source.sum()),
                         'skeleton_source_changed_voxels': int(np.count_nonzero(source != mask))}
