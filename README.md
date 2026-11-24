# Mitotyping

A local Python workbench for measuring and exploring individual 3D mitochondria.
Extract 15 morphology/network features from instance-label TIFFs, compare Lee and
TEASAR skeletons, perform PCA/HDBSCAN/UMAP, and select a population-plot point to
inspect its mask and skeleton in 3D.

This repository distributes the **source code**. The Streamlit app runs on your
computer and accesses your local files. Publishing this repository does not deploy
a public data-analysis server. Experimental skeleton methods and clusters require
scientific validation; the synthetic demo is an interface example, not a biological
benchmark.

## Quick start on Windows

Install **64-bit Python 3.11**, enable its PATH option, and install Git. Then open
PowerShell in a directory where you want the project. Once this repository is
published, clone it with:

```powershell
git clone https://github.com/okovtun86/mitotyping.git
cd mitotyping
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-release.txt
```

`requirements-release.txt` records the direct dependency versions used to validate
this release; pip resolves transitive dependencies. It includes the app, scientific
pipeline. Alternatively, use `requirements-app.txt` for the app.

Create a small synthetic dataset and a completed analysis to explore immediately:

```powershell
.\.venv\Scripts\python.exe create_app_demo.py
.\.venv\Scripts\python.exe mitotyping.py `
  --manifest app_demo/manifest.csv --output app_demo/analysis `
  --min-terminal-length 0 --min-cluster-size 3 --min-samples 2
.\.venv\Scripts\python.exe -m streamlit run mitotyping_app.py `
  --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. Keep the terminal open while using the app; Ctrl+C stops
the server. Batch jobs run as separate processes and may continue if the server
stops. Check job history when restarting rather than accidentally starting duplicates.
Use a new output directory for every analysis. The demo generator also refuses to
overwrite an existing app_demo folder.

For macOS/Linux, create the environment with `python3.11 -m venv .venv` and replace
`.\.venv\Scripts\python.exe` with `./.venv/bin/python` in the commands above. Numeric
tests and UI checks are configured for Windows and Linux on Python 3.11; local
release validation was performed on Windows, not every possible platform.

## Input and analysis choices

- **TIFF:** a 3D integer instance-label stack; background 0, each mitochondrion a
  distinct positive ID. A binary stack is one instance even if it has fragments.
- **Calibration:** supply actual voxel sizes in **Z, Y, X micrometers**. The program
  does not infer spacing from TIFF metadata.
- **Batch manifest:** columns are `path,sample_id,condition,replicate,z_um,y_um,x_um`.
  Relative paths resolve against the manifest directory. Sample IDs must be unique;
  use true biological replicate metadata when known. `manifest_example.csv` is a
  template with illustrative calibration, not real data.


In the app, **Configure & run** sets input, QC, skeleton and modeling parameters;
**Preview before run** inspects one label before a batch; **Explore & inspect**
loads an analysis folder containing assignments.csv. Click a plot point or choose
an object from the dropdown, rotate the 3D scene, inspect slices, and compare
skeleton settings. A preview never changes the stored PCA or cluster assignments.
Launch a new analysis to use new settings across the population.

## Tests and troubleshooting

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_mitotyping.py test_app.py
.\.venv\Scripts\python.exe test_app_ui.py
```

The UI smoke test requires the generated and analyzed app_demo above. CI generates
its own demo automatically. Numerical checks cover calibration, skeleton topology,
fragment handling, TEASAR and plot/object identity. The UI check
exercises the explorer, pre-run previews, comparison panel and object selection.

- **Python is not found:** install Python 3.11 and reopen the terminal; try
  `py -3.11 --version` on Windows. The source uses Python 3.10+ syntax, but the
  validated dependency set targets Python 3.11.
- **Import/module error:** install dependencies with the exact `.venv` interpreter
  used to launch the app. Do not copy an existing environment between computers.
- **Output already exists:** choose a new folder; old results are deliberately
  not overwritten.
- **Source TIFF not found:** restore or relocate the input paths recorded in the
  assignments/manifest. Copying only an analysis CSV is insufficient for 3D inspection.
- **All objects unassigned:** inspect QC and missing-feature exclusions before
  interpreting HDBSCAN output. Finding a cluster is not guaranteed or required.
- **Port 8501 is busy:** add `--server.port 8502` and open the corresponding URL.
- **Large objects:** previews clean fragments and recrop at full resolution first,
  then automatically downsample to the selected interactive voxel budget. Coarse
  previews and their recomputed skeleton metrics are explicitly marked approximate;
  saved features, PCA and full-resolution batch analysis are unchanged. Reading the
  original TIFF and full-resolution component labeling can still require substantial RAM.

## Publish this project to GitHub (owner instructions)

The intended repository is **okovtun86/mitotyping**, with **public** visibility.
Use the prepared source-only release folder; do not upload the
entire working directory. The packager uses an explicit allowlist and excludes
research TIFFs/meshes, results, virtual environments, local manifests, logs and job
state. A ZIP and SHA-256 file inventory are generated alongside the folder.

### Option A: GitHub Desktop

1. Install [GitHub Desktop](https://desktop.github.com/) and sign in to **okovtun86**.
2. Choose **File > Add local repository** and select the prepared
   `github_release/mitotyping` folder. If Git metadata has not been initialized,
   use its create-repository option in that folder, or run `git init -b main` there.
3. Review the listed files. There should be source, tests, requirements and docs,
   with no raw microscopy data, generated masks, results, credentials or environment.
4. Enter a commit summary such as `Initial mitotyping app release` and commit to
   main. GitHub Desktop may first request your Git author name/email.
5. Click **Publish repository**. Select owner **okovtun86**, name **mitotyping**,
   and uncheck **Keep this code private** to use the requested public visibility.
6. Verify the repository at https://github.com/okovtun86/mitotyping and open its
   README. The Actions tab shows the automated checks once they run; local test
   success does not imply hosted CI has already passed.

### Option B: Git and a repository created in the browser

1. At https://github.com/new, choose owner **okovtun86**, name **mitotyping**, and
   **Public**. Leave README, .gitignore and license initialization unchecked for
   this initial import, so the new remote is empty.
2. Open PowerShell inside the prepared source-only `github_release/mitotyping`
   folder. If Git has no author configured, set your actual author identity with
   `git config user.name "YOUR NAME"` and `git config user.email "YOUR COMMIT EMAIL"`
   after initializing the repository. GitHub's account settings show your private
   commit email if you prefer it.
3. Run:

```powershell
git init -b main
git status --short
git add .
git diff --cached --stat
git commit -m "Initial mitotyping app release"
git remote add origin https://github.com/okovtun86/mitotyping.git
git push -u origin main
```

If a remote is already configured, inspect `git remote -v` before adding it again.
If the repository already contains history, integrate that history rather than
force-pushing over it. Complete GitHub's sign-in flow when requested; do not put a
token or password in a script, README or repository URL.

### Later updates

Edit the published checkout, run the tests, inspect the diff, commit and push:

```powershell
git status --short
git diff
git add .
git diff --cached --stat
git commit -m "Describe the change"
git push
```

The default .gitignore excludes data/result CSVs; manifest_example.csv is explicitly
included. Add a deliberate exception if you later publish a carefully reviewed
example. GitHub does not need your virtual environment or biological dataset to
distribute the app. Other users generate the small synthetic demo locally.

No project-wide software license has been selected automatically. Choose an
appropriate license before describing the repository as open source or inviting
reuse; dependency licenses remain with their respective projects. The skeleton
workflow originated from a collaborator-provided lab snippet, with later method
and UI additions; preserve relevant attribution in future releases.
See [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).

Official publishing instructions: [create a repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/creating-a-new-repository)
and [add locally hosted code](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).

## Local interactive app

The Streamlit workbench runs locally in a browser, using the existing Python
pipeline. Install the additional UI and TEASAR dependencies, then launch:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run mitotyping_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the localhost address printed in the terminal (normally http://127.0.0.1:8501).
The interface provides:

- **Configure & run:** select an existing manifest or label TIFF, physical spacing,
  skeleton method/conditioning/pruning, QC, model features, PCA, HDBSCAN and UMAP
  settings. Start a batch in a separate background process, inspect logs and
  recover job history. Use a new output folder; existing results are not overwritten.
- **Explore & inspect:** load a completed analysis folder, choose plot axes and
  coloring, and click a PCA/UMAP point to select its exact sample/label identity.
  Inspect a rotatable mask surface with skeleton overlay, an XY slice, saved
  features, QC flags, and filtered downloadable measurements. Objects excluded
  from embeddings remain accessible through the object dropdown.
- **Preview before run:** choose a label TIFF, label ID and physical spacing;
  inspect an individual skeleton before launching a full batch. In the explorer,
  compare alternative skeleton settings beside the saved-run baseline. Previews
  never update old feature tables, PCA coordinates or clustering assignments.

Both plot axes include PCA/UMAP coordinates and all 15 measured features, so plots
such as volume versus sphericity or skeleton length versus branching are available
without recalculating an embedding. Point selection updates the object in the lower
panel through a chart callback; trace-local indices are mapped to the original
sample/label identity. The object dropdown remains available for direct selection.

Preview caches hold at most three objects. Source TIFFs are read as full stacks,
and fragment cleanup is performed at full resolution before recropping to the
retained component with a one-voxel margin. This removes the large viewing extent
caused by distant discarded pixels. The original-label view is restricted to this
same crop; the audit reports any original voxels outside it.

If the retained crop still exceeds the interactive budget (default 2 million voxels;
selectable from 0.25 to 5 million), the preview uses any-occupied-voxel block pooling.
Display voxel spacing is multiplied by the pooling factor to preserve physical
calibration. Thin structures remain visible, but apparent thickness, topology and
extent can change, especially at partial edge blocks. Skeletons are recomputed on
this coarse grid, and their preview metrics are approximate. A warning identifies
the resolution factor and shape. These previews never overwrite the full-resolution
feature table or PCA/clustering results; batch calculations are unchanged.

Full-resolution source reading and connected-component cleanup still require RAM;
this initial version does not stream large stacks. Display surfaces may additionally
use coarser mesh sampling. Source TIFFs must remain accessible at their recorded
paths. Baseline previews use recorded run settings and current files/libraries;
changing preview resolution is not a recalculation of the saved batch analysis.

A small, explicitly synthetic example is provided under `app_demo/` in this working
copy. To create it on another installation, run `python create_app_demo.py`, then
analyze `app_demo/manifest.csv` using `--min-terminal-length 0 --min-cluster-size 3
--min-samples 2 --output app_demo/analysis`. These are UI test objects, not a
biological validation set. Select your real results directory in the explorer.

### Comparing skeleton methods and artifacts

**Lee** remains the default topology-preserving 3D thinning method. **TEASAR** uses
Kimimaro's distance-guided path tracing with physical voxel calibration; its
invalidation scale and constant control path coverage. It is an experimental
alternative here, not a validated replacement for mitochondrial topology.
Kimimaro's graph is rasterized back onto the voxel grid before the same Skan
measurements are computed. Rasterization/digital adjacency can reintroduce cycles,
so this implementation does not guarantee a cycle-free skeleton.

New CLI options are also available without the app:

```powershell
python mitotyping.py --manifest manifest.csv --output results_teasar --skeleton-method teasar --min-terminal-length 0 --teasar-scale 1.5 --teasar-const-um 0.05
```

`--skeleton-smoothing-um` sets a physical Gaussian sigma and thresholds at 0.5;
`--skeleton-fill-cavities` fills enclosed cavities. Both are off by default and
affect **only the skeleton source**, leaving the morphology mask and its volume,
surface, sphericity and other morphology features unchanged. They can alter
topology, remove thin structures or erase true cavities; cavity filling does not
necessarily close through-holes. Inspect the conditioned source mask and compare
measurements before applying either option across a dataset. These skeleton-only
features and morphology may therefore refer to different shapes when conditioning
is deliberately enabled, and that choice is recorded in the run metadata.

New diagnostics include `graph_cycle_rank`, skeleton method, source voxel count and
changed source voxel count. Graph cycle rank is E - V + C in the Skan pixel graph;
it includes digital cycles and is not an anatomical loop count. `closed_loop_count`
counts identified closed Skan paths, a different quantity. Neither should be used
to automatically delete all loops. Genuine ring shapes, cavities, surface
reconstruction, boundary roughness and discretization can all affect skeletons.
Lee and TEASAR measurements require separate scientific validation.

References: [3D Lee thinning](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.skeletonize),
[Kimimaro / TEASAR](https://github.com/seung-lab/kimimaro),
[Streamlit plot selection](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart).



Research proof-of-principle pipeline for **3D instance-labeled TIFFs**, producing
all 15 requested features, distribution plots, PCA, UMAP visualization and HDBSCAN
clustering. Python **3.10+** is required. This is an exploratory implementation;
synthetic correctness checks do not replace validation against representative
segmented mitochondria and expert-reviewed skeletons.

## Install and run (PowerShell)

Run from this directory with a Python 3.10+ interpreter:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe mitotyping.py --input labels.tif --spacing 0.3 0.1 0.1 --condition control --replicate 1 --output results_single
```

Spacing is explicitly **Z Y X in micrometers**. The example spacing is illustrative:
replace it with the actual acquisition calibration. TIFF metadata is not used to
infer physical spacing. Each positive integer denotes one mitochondrion; zero is
background. Adjacent distinct labels remain distinct. A binary TIFF is interpreted
as a single instance, not automatically separated into objects. Files must contain
one 3D ZYX stack (generic QYX/IYX TIFF stack axes are accepted as ZYX); ambiguous
non-singleton channel/time axes and floating-point label arrays are rejected.

For multiple samples, edit `manifest_example.csv` with actual files and calibration:

```powershell
.\.venv\Scripts\python.exe mitotyping.py --manifest manifest_example.csv --output results_batch
.\.venv\Scripts\python.exe -m unittest -v test_mitotyping.py
```

Relative TIFF paths resolve against the manifest's directory. `sample_id` identifies
one stack and must be unique. `replicate` identifies a biological replicate within
condition; multiple stacks from that replicate use different sample IDs and the
same replicate ID. Repeated measurements and pairing across conditions are not
modeled automatically. Use a new/empty output directory for every run.

## Measurement definitions

| Output column | Definition |
|---|---|
| volume_um3 | Native labeled voxel count × dz × dy × dx |
| surface_area_um2 | Area of a zero-padded marching-cubes mesh at level 0.5 with physical spacing |
| sa_to_volume_um_inv | SA / V |
| sphericity | pi^(1/3) × (6V)^(2/3) / SA |
| elongation | sqrt(lambda1 / lambda2) |
| flatness | sqrt(lambda2 / lambda3), larger means flatter |
| feret_max_um | Exact maximum pairwise distance among mesh convex-hull vertices |
| skeleton_length_um | Sum of Skan branch lengths on the full pruned skeleton by default; reference mode uses backbone + accepted side lengths |
| branch_count | Number of Skan paths on the final accepted mask |
| branch_point_count | Number of 26-connected regions of degree >=3 skeleton voxels |
| endpoint_count | Number of skeleton voxels with one occupied 26-neighbor (reference rule) |
| mean_branch_length_um | Arithmetic mean over final-mask Skan path lengths |
| tortuosity | Unweighted mean of eligible open-branch length / endpoint chord |
| mbi_um_inv | branch_point_count / skeleton_length_um |
| mci | SA^3 / (36 × pi × V^2) = sphericity^(-3) |

Principal eigenvalues lambda1 >= lambda2 >= lambda3 come from covariance of physical
voxel centers, plus diag(dz²,dy²,dx²)/12 to account for uniform voxel interiors.
Consequently a one-voxel-thick object still has finite physical thickness.
These axis-ratio conventions differ from some software's inverse-ratio definitions.

### Skeleton workflow aligned to the supplied lab snippet

`skeleton_analysis.py` implements native-grid Lee 3D thinning using the modern
`skeletonize(..., method="lee")` replacement for removed `skeletonize_3d`. Physical
spacing calibrates graph lengths; the label grid is **not resampled**. The former
`--skeleton-step` option is removed. Each object is skeletonized independently with
background padding only after the minor-fragment policy described below. There is
no opening, closing, hole filling, or relabeling preprocessing. Existing small-object
QC only flags objects and excludes them from downstream analysis. The input TIFF
is never changed.

**Default `--skeleton-mode full` retains the entire pruned skeleton.**
`kept_labels.tif` equals `pruned_labels.tif`, and all network measurements use that
same full mask. The existing 1 um pruning threshold is unchanged. Backbone and
side-branch classification are diagnostic outputs and do not trim the final mask.
`--min-side-length` and `--backbone-overlap` affect only those diagnostics in full
mode. `skeleton_length_um` equals the sum of final branch lengths, and MBI uses
that length. This replaces the previously default backbone-only selection.

The reference steps, available with `--skeleton-mode reference`, are:

1. Thin the original object mask on the native voxel grid.
2. Iteratively remove Skan type-1 terminal paths shorter than **1 um**, keeping
   voxels with at least three occupied neighbors; stop when unchanged or after
   20 iterations. Set `--min-terminal-length 0` to disable removal.
3. Find a geodesic backbone on the physically weighted 26-neighbor graph.
4. Classify the pruned Skan paths relative to that backbone. Eligible side paths
   must have type 1, length at least **2 um**, and touch its 3x3x3 neighborhood.
5. Keep the exact backbone mask plus accepted side paths. Define total length as
   the Skan length of the backbone mask plus the sum of accepted side-path lengths.

`--min-terminal-length` and `--min-side-length` change these thresholds in um.
`--keep-largest-skeleton-component` enables the reference's optional largest
component step (off by default). It uses the reference's 6-connected labeling.

Two details in the supplied code affect reference selection and backbone diagnostics:

- Although called endpoint-to-endpoint, its geodesic search takes the longest
  finite shortest path **from an endpoint to any node**, when at least two
  endpoints exist. With fewer than two, it falls back to the largest 6-connected
  component. In particular, a diagonal loop may be fragmented by that fallback.
- Its backbone classification tests **any shared voxel**. A shared junction can
  therefore mark a side path as backbone, and exclude it from the accepted side
  paths. Default `--backbone-overlap any` matches this literal behavior. Use
  `--backbone-overlap nonjunction` to ignore shared degree >=3 junction voxels in
  that test; this intentional alternative can change side counts and lengths and
  does not reproduce the original classification exactly.

Branch count, mean branch length and tortuosity describe Skan paths on the final
accepted mask. In **reference mode only**, the reference total-length rule is exported as `skeleton_length_um`;
`accepted_mask_skan_length_um` additionally reports the re-summarized final-mask
length. They need not agree, so `branch_count * mean_branch_length_um` need not equal
the reference total length. `n_side_branches` is a separate diagnostic, not a
replacement for the requested total branch count. Chords use physical Skan path
endpoint coordinates. Skan type-3/zero-chord paths have undefined tortuosity.
Zero-length skeletons have undefined MBI; missing branches have undefined mean
branch length. Empty/point skeletons retain the object rather than dropping it
as the reference does. `skeleton_mode` identifies the measurement convention, and
`skeleton_retained_fraction` reports final/raw skeleton voxel count (undefined for
an empty raw skeleton). To reproduce the earlier selection explicitly, use
`--skeleton-mode reference --min-terminal-length 1 --min-side-length 2`.

MBI retains the agreed **connected junction-region count / total length** definition.
The reference instead reports the number of junction voxels; that is available
separately as `junction_voxel_count`. This avoids silently redefining MBI when a
junction spans several voxels. Endpoint and junction voxel counts use the reference's
26-neighbor convolution, whereas Skan uses its own path graph for branch lengths.
These graph conventions can differ at digital corners. Undefined values are empty
CSV cells. Inspect saved skeletons before interpreting network features.

Skan 0.13.1 can raise `index pointer size 1 should be 2` on a lone three-voxel
cycle left after pruning. A narrowly validated fallback traces that triangle on
Skan's own weighted graph, with one closed branch and undefined tortuosity. It
does not remove voxels or suppress unrelated Skan exceptions.

For a visual audit, add `--save-skeletons`. This writes original-label-ID TIFFs
for raw, pruned, backbone and accepted skeletons on the original grid under
`skeletons/sample_NNNN/`, with a `sample_id.txt` mapping. Original IDs remain intact;
the separate compact labels used internally for bounding boxes do not alter inputs.
This option holds four additional full-stack arrays in memory.

To compare with a trusted saved copy of the supplied snippet (preprocessing
disabled in the comparison):

```powershell
.\.venv\Scripts\python.exe validate_reference_alignment.py "path\to\Pasted text.txt"
```

Mesh surface area is an estimator and differs from voxel volume geometry, especially
for small objects. Sphericity above one is flagged and never clipped; MCI may fall
below one for those discretized estimates. Feret is exact for the generated mesh,
not a resolution-independent continuum diameter; its worst-case runtime is quadratic
in convex-hull vertex count, with bounded pairwise-distance block memory.

## QC and model representation

All objects are exported, including failures and QC flags. Before measuring a label,
the default **minor-fragment policy** finds its 26-connected components. If the
largest contains **at least 99% of the original label's voxels**, detached fragments
are removed and that component is used consistently for **all 15 features**, branch
classification and saved skeletons. The label gets `minor_fragments_removed` and can
enter downstream analysis if it passes the other QC checks. The 1% limit applies to
the **total** discarded volume, not each fragment separately. No connections are
invented, and distinct instance IDs are never merged or renumbered.

Disconnected labels below the threshold remain unmodified in descriptive exports,
get `disconnected_label`, and stay excluded for review. They are not split into
additional mitochondria. The 99% cutoff is a configurable starting policy requiring
visual validation; it does not establish that discarded fragments are artifacts.
`--min-largest-component-fraction 0.995` makes it stricter; use `1` to restore strict
disconnected-label exclusion. Values must be greater than 0.5 and at most 1.

Audit fields in `features.csv` and `assignments.csv`:

- `original_voxel_count`, `retained_voxel_count`, `removed_voxel_count`.
- `largest_component_voxel_count`, `largest_component_fraction`.
- `removed_volume_fraction` (0 to 1; multiply by 100 for percent),
  `minor_fragments_removed` (boolean).
- `component_count` (original), `retained_component_count` (measured mask).
- `original_touches_border`, `touches_border` (measured mask).

`voxel_count` now means the measured/retained count and agrees with `volume_um3`.
For rejected labels, retained count equals original count and removed fraction is
zero, because no cleanup was applied; inspect `largest_component_fraction` for their
fragment burden. Compare original count with older results when auditing changes.

Default analysis excludes objects whose **measured mask** touches stack borders,
labels still disconnected after this policy, objects with fewer than 10 retained
native voxels, measurement failures, and disconnected skeletons. A removed artifact
at the stack boundary does not make an interior retained object border-truncated.
`--include-border` and `--min-voxels` change these policies. Padded border meshes close
truncated objects; their measurements are incomplete when deliberately included.
The independent `--keep-largest-skeleton-component` option acts later on skeletons
and does not change this object-mask policy. `run_metadata.json` records the policy.

All 15 features get histograms, ECDF data, sample summaries and Pearson/Spearman
correlation tables. Histograms use shared Freedman-Diaconis bin edges across
conditions, capped at 200 bins. Plots display proportions; exported bin tables also
contain counts. ECDF tables preserve the empirical steps. Distributions use
QC-eligible objects and finite values for each feature individually.

Default modeling uses volume, sphericity, elongation, flatness, skeleton length,
branch count, junction count, endpoint count and tortuosity. Other derived/size
features remain available in the exports. Customize with `--model-features` and
comma-separated output column names. MCI and sphericity cannot both be selected.

Modeling uses complete cases over the selected features: undefined tortuosity, for
example, excludes that object from the default model but not from distributions of
its other features. To model loops/point skeletons too, explicitly omit tortuosity
from `--model-features`; no synthetic tortuosity values are imputed. This selection
can bias the modeled population, so inspect exclusion percentages by sample.

The default transform is log1p on selected features except sphericity, followed by
zero-variance removal, greedy absolute Spearman correlation pruning at 0.95,
z-score standardization, and PCA retaining at least 95% of variance. Feature order
determines which highly correlated feature survives. Use `--transform none` for
z-scores without logarithms. Correlation pruning is heuristic; it does not guarantee
statistical independence. Scaling and PCA fit jointly across samples, weighted per
mitochondrion, so stacks with many objects contribute more strongly.

HDBSCAN runs on retained PCA scores by default (`--cluster-space standardized`
uses standardized features). Defaults: `--min-cluster-size 20 --min-samples 5`.
UMAP visualizes that same representation and never supplies clustering coordinates.
Use `--skip-umap` to omit it. The seed defaults to 42. HDBSCAN membership strengths
are algorithmic scores, not probabilities of biological class membership.

## Outputs and interpretation

- `features.csv`: all labels, all 15 features, calibration, QC and diagnostics.
- `branches.csv`: per-branch length, loop flag and tortuosity.
- `branch_classification.csv`: pruned-skeleton Skan paths and reference backbone/side
  classification; these are a different path set from final-mask `branches.csv`.
- Additional features include backbone length, side length/count, raw/pruned/final
  skeleton voxel counts, accepted-mask Skan length, and junction voxel count.
- `distributions/*.png`, `histogram_bins.csv`, `ecdf.csv`: condition distributions.
- `sample_feature_summaries.csv`: per-sample counts, means, medians and quartiles.
- `histogram_bins_by_sample.csv`, `ecdf_by_sample.csv`: full per-sample distributions.
- `correlation_*.csv`: all-feature redundancy reports.
- `standardized_features.csv`, `pca_components.csv`, `pca_variance.csv`: model audit data.
- `assignments.csv`: all objects with cluster/exclusion status, PCA and UMAP coordinates.
- `pca_by_*.png`, `umap_by_*.png`: plots colored by condition and cluster.
- `cluster_median_profiles.csv`: descriptive feature medians for modeled populations.
- `cluster_frequencies_by_sample.csv`, `cluster_frequencies_by_replicate.csv`:
  counts and percentages including unassigned and excluded statuses in denominators.
- `cluster_frequencies_pooled.csv`: pooled condition percentages, weighted by object count.
- `cluster_percent_replicate_summary.csv`: equal-replicate means and descriptive SDs.
- `cluster_parameter_sensitivity.csv`: min-cluster-size sensitivity in a fixed
  representation; adjusted Rand scores include noise as a category.
- `exploratory_mixture_bic.csv`: one- to four-component Gaussian mixture BIC scores
  for sufficiently variable condition/feature distributions with at least 20 objects.
- `run_metadata.json`, `resolved_manifest.csv`, `run.log`: parameters, versions,
  exclusions, fitted scaling/PCA parameters and processing messages.

Mixture components do not prove modes; discrete counts can also be poorly described
by Gaussian mixtures. No unimodal/bimodal/multimodal classification is asserted.
Cluster parameter sensitivity is not bootstrap or held-out-sample validation.
Before assigning biological names, review representative 3D instances, repeat the
analysis across resampling/preprocessing choices and biological samples, and confirm
that apparent populations are not driven by resolution, segmentation or batch effects.
The pipeline does not perform hypothesis tests or infer biological significance from
pooled mitochondria. Condition comparisons should account for biological replication.

Whole TIFFs and compact label arrays are held in memory. Native-grid thinning and
geodesic graph construction can still be expensive for large objects; no interactive
3D mesh viewer or expert validation is bundled. Native-grid thinning on anisotropic
data need not equal physically isotropic thinning; this is an intentional reference
alignment rather than a claim that either convention is universally preferable.

API references: [scikit-image measurement](https://scikit-image.org/docs/stable/api/skimage.measure.html),
[scikit-learn HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html),
[PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html),
and [UMAP parameters](https://umap-learn.readthedocs.io/en/latest/parameters.html).
Skeleton APIs: [Skan](https://skeleton-analysis.org/stable/api/skan.csr.html) and
[Lee thinning](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.skeletonize).
