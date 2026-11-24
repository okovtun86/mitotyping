"""Create a small, clearly synthetic UI demonstration; does not use biological data."""
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile


def main():
    root = Path(__file__).resolve().parent / 'app_demo'
    if root.exists():
        raise ValueError('app_demo already exists; existing files are not overwritten')
    (root / 'labels').mkdir(parents=True)
    z, y, x = np.indices((21, 33, 51))
    z, y, x = z - 10, y - 16, x - 25
    rows = []
    for i in range(12):
        kind = ('compact', 'elongated', 'branching')[i // 4]
        length = (5 if kind == 'compact' else 12) + i % 4
        radius = 3 + (i % 3) * .5
        mask = (x / length)**2 + (y / radius)**2 + (z / radius)**2 <= 1
        if kind == 'branching':
            side = ((x - 2) / radius)**2 + ((y - 3) / 8)**2 + (z / radius)**2 <= 1
            mask |= side
        path = root / 'labels' / f'demo_{kind}_{i}.tif'
        tifffile.imwrite(path, mask.astype(np.uint8), compression='deflate', photometric='minisblack',
                         metadata={'axes':'ZYX'})
        rows.append(dict(path=str(path), sample_id=path.stem, condition='synthetic_demo',
                         replicate='demo', z_um=.05, y_um=.05, x_um=.05))
    pd.DataFrame(rows).to_csv(root / 'manifest.csv', index=False)
    print(root / 'manifest.csv')


if __name__ == '__main__':
    main()
