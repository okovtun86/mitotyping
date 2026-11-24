"""Local mitotyping workbench: python -m streamlit run mitotyping_app.py"""
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from skimage.measure import marching_cubes
from skan.csr import skeleton_to_csgraph
from app_support import ROOT, read_results, preview_object, start_job, update_plot_selection, plot_axis_options
from mitotyping import FEATURES, DEFAULT_MODEL_FEATURES

st.set_page_config(page_title='Mitotyping workbench', layout='wide')
st.title('Mitotyping workbench')
st.caption('Local analysis · compare skeletons · explore mitochondrial populations')


@st.cache_data(max_entries=4, show_spinner=False)
def cached_results(directory, modified):
    return read_results(directory)


@st.cache_data(max_entries=3, show_spinner=False)
def cached_preview(path, label, spacing, settings_json, modified):
    """Preview schema 2: recropped masks, adaptive resolution and display spacing."""
    result = preview_object(path, label, spacing, json.loads(settings_json))
    # Skan's diagnostic DataFrame is not needed in the browser.
    result.pop('classification', None)
    return result


def view3d(mask, skeleton, spacing, show_mask=True):
    fig = go.Figure()
    if mask.any() and show_mask:
        # Limit only display mesh detail; numerical calculations use full masks.
        step = max(1, int(np.ceil((mask.size / 2_000_000) ** (1 / 3))))
        vertices, faces, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), .5,
                                              spacing=spacing, step_size=step)
        vertices -= np.asarray(spacing)
        fig.add_trace(go.Mesh3d(x=vertices[:, 2], y=vertices[:, 1], z=vertices[:, 0],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], opacity=.22, color='#5f9cba',
            name='Retained mask', hoverinfo='skip'))
    if skeleton.any():
        graph, coordinates = skeleton_to_csgraph(skeleton, spacing=spacing)
        points = np.column_stack(coordinates) * np.asarray(spacing)
        upper = graph.tocoo()
        edges = np.column_stack((upper.row, upper.col))
        edges = edges[edges[:, 0] < edges[:, 1]]
        if len(edges):
            xyz = np.full((len(edges), 3, 3), np.nan)
            xyz[:, 0] = points[edges[:, 0]][:, ::-1]
            xyz[:, 1] = points[edges[:, 1]][:, ::-1]
            xyz = xyz.reshape(-1, 3)
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                mode='lines', line={'color':'#d34a39', 'width':5}, name='Skeleton'))
        else:
            fig.add_trace(go.Scatter3d(x=points[:, 2], y=points[:, 1], z=points[:, 0],
                mode='markers', marker={'color':'#d34a39', 'size':4}, name='Skeleton points'))
    fig.update_layout(height=490, margin=dict(l=0, r=0, t=20, b=0),
                      scene=dict(aspectmode='data', xaxis_title='X (um)', yaxis_title='Y (um)', zaxis_title='Z (um)'))
    return fig


def config_panel():
    with st.form('new_run'):
        st.subheader('Configure a new analysis')
        source_type = st.radio('Input type', ['manifest', 'single TIFF'], horizontal=True)
        source = st.text_input('Manifest CSV or instance-label TIFF path',
                              value=str(ROOT / 'app_demo' / 'manifest.csv'))
        a, b, c = st.columns(3)
        z = a.number_input('Z voxel size (um), single TIFF only', min_value=.000001, value=.024, format='%.6f')
        y = b.number_input('Y voxel size (um), single TIFF only', min_value=.000001, value=.024, format='%.6f')
        x = c.number_input('X voxel size (um), single TIFF only', min_value=.000001, value=.024, format='%.6f')
        a, b = st.columns(2)
        condition = a.text_input('Condition, single TIFF only', 'unspecified')
        replicate = b.text_input('Biological replicate, single TIFF only', '1')
        output = st.text_input('New output folder', str(ROOT / 'app_runs' / datetime.now().strftime('run_%Y%m%d_%H%M%S')))
        a, b, c = st.columns(3)
        method = a.selectbox('Skeleton method', ['lee', 'teasar'])
        terminal = b.number_input('Terminal pruning threshold (um)', min_value=0., value=0., step=.05)
        mode = c.selectbox('Retained skeleton', ['full', 'reference'])
        a, b, c = st.columns(3)
        smoothing = a.number_input('Skeleton-only Gaussian sigma (um)', min_value=0., value=0., step=.01)
        cavities = b.checkbox('Fill enclosed cavities for skeleton only', value=False)
        largest = c.checkbox('Keep largest skeleton component only', value=False)
        a, b, c = st.columns(3)
        scale = a.number_input('TEASAR invalidation scale', min_value=.01, value=1.5)
        const = b.number_input('TEASAR invalidation constant (um)', min_value=0., value=.05, step=.01)
        side = c.number_input('Reference minimum side length (um)', min_value=0., value=2.)
        a, b, c = st.columns(3)
        fraction = a.number_input('Largest-component fraction for artifact rescue', min_value=.500001, max_value=1., value=.99, format='%.4f')
        minvox = b.number_input('Minimum retained voxel count', min_value=1, value=10)
        border = c.checkbox('Include border-truncated labels', False)
        with st.expander('PCA, clustering and feature selection'):
            selected_features = st.multiselect('Model features', FEATURES, default=DEFAULT_MODEL_FEATURES)
            a, b, c = st.columns(3)
            variance = a.number_input('PCA retained variance', min_value=.01, max_value=.9999, value=.95)
            cluster_size = b.number_input('HDBSCAN minimum cluster size', min_value=2, value=20)
            min_samples = c.number_input('HDBSCAN minimum samples', min_value=1, value=5)
            a, b, c = st.columns(3)
            transform = a.selectbox('Feature transformation', ['log1p', 'none'])
            correlation = b.number_input('Absolute Spearman pruning threshold', min_value=.01, max_value=1., value=.95)
            space = c.selectbox('Clustering representation', ['pca', 'standardized'])
            a, b, c = st.columns(3)
            neighbors = a.number_input('UMAP neighbors', min_value=2, value=15)
            seed = b.number_input('Random seed', min_value=0, value=42)
            skip_umap = c.checkbox('Skip UMAP', False)
        save_skeletons = st.checkbox('Save all four skeleton TIFFs', True)
        submitted = st.form_submit_button('Start analysis', type='primary')
    if submitted:
        try:
            if not selected_features:
                raise ValueError('Choose at least one model feature')
            active = st.session_state.get('job_path')
            if active and Path(active).exists() and json.loads(Path(active).read_text())['status'] in ('queued', 'running'):
                raise ValueError('This app session already has an active job')
            if method == 'teasar' and importlib.util.find_spec('kimimaro') is None:
                raise ValueError('Kimimaro is not installed; install requirements-app.txt')
            settings = dict(source_type='manifest' if source_type == 'manifest' else 'tiff', source=source,
                spacing=[z,y,x], condition=condition, replicate=replicate, output=output,
                skeleton_method=method, min_terminal_length=terminal, skeleton_mode=mode,
                skeleton_smoothing_um=smoothing, skeleton_fill_cavities=cavities,
                keep_largest_skeleton_component=largest, teasar_scale=scale, teasar_const_um=const,
                min_side_length=side, min_largest_component_fraction=fraction, min_voxels=minvox,
                include_border=border, model_features=selected_features, pca_variance=variance,
                min_cluster_size=cluster_size, min_samples=min_samples, transform=transform,
                correlation_threshold=correlation, cluster_space=space, umap_neighbors=neighbors,
                seed=seed, skip_umap=skip_umap, save_skeletons=save_skeletons)
            path, pid = start_job(settings)
            st.session_state['job_path'] = str(path)
            st.success(f'Background job started (runner {pid}). Refresh status below to check progress.')
        except (ValueError, OSError) as error:
            st.error(str(error))
    jobs = sorted((ROOT / '.app_jobs').glob('*/job.json'), key=lambda p:p.stat().st_mtime, reverse=True) if (ROOT / '.app_jobs').exists() else []
    if jobs:
        job = st.selectbox('Job history', jobs, format_func=lambda p: str(p.parent.name)[:12])
        if st.button('Refresh job status'):
            st.rerun()
        try:
            state = json.loads(job.read_text(encoding='utf-8'))
            st.write('Status:', state['status'], ' | Output:', state['output'])
            if state.get('error'):
                st.error(state['error'])
            log = job.parent / 'run.log'
            if log.exists():
                with st.expander('Recent processing log', expanded=state['status'] == 'failed'):
                    st.code('\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-30:]))
            if state['status'] == 'complete' and st.button('Explore this completed run'):
                st.session_state['results_path'] = state['output']
        except (ValueError, OSError) as error:
            st.warning(str(error))


def on_population_select(chart_key, trace_keys):
    # Selection callbacks run before the rerun and before the object widget.
    update_plot_selection(st.session_state, st.session_state.get(chart_key, {}), trace_keys)


def preview_notice(data, label):
    info = data['preview_info']
    if info['approximate']:
        st.warning(f"{label}: approximate {info['downsample_factor']}x block-downsampled preview "
                   f"({tuple(info['display_shape_zyx'])} voxels). The skeleton is recomputed on this coarse grid; "
                   'its preview metrics are approximate. Saved features, PCA and batch measurements stay full resolution.')
    clipped = data['audit'].get('original_display_clipped_voxels', 0)
    if clipped:
        st.caption(f'{label}: {clipped:,} discarded original-label voxels lie outside the retained-component viewing crop.')


def inspect(frame, metadata, result_directory):
    args = metadata.get('arguments', {})
    st.subheader('Linked population and object explorer')
    axes = plot_axis_options(frame)
    a, b, c = st.columns(3)
    xaxis = a.selectbox('Horizontal dimension', axes or FEATURES, index=0)
    y_options = axes or FEATURES
    yaxis = b.selectbox('Vertical dimension', y_options, index=min(1,len(y_options)-1))
    color = c.selectbox('Color by', [k for k in ['cluster', 'condition', 'qc_eligible'] + FEATURES if k in frame])
    st.caption('Both axes can be PCA coordinates, UMAP coordinates, or any of the 15 measured features. '
               'Click a point to load that exact sample and label below.')
    statuses = st.multiselect('Assignment status / clusters', sorted(frame.cluster.unique()), default=sorted(frame.cluster.unique()))
    subset = frame.loc[frame.cluster.isin(statuses)].copy()
    if subset.empty:
        st.info('No objects match this filter.')
        return
    plotted = subset.dropna(subset=[xaxis, yaxis])
    if not plotted.empty:
        plot_frame = plotted.copy()
        if color == 'qc_eligible':
            plot_frame[color] = plot_frame[color].astype(str)
        fig = px.scatter(plot_frame, x=xaxis, y=yaxis, color=color, custom_data=['object_key'],
            hover_data=['sample_id','label_id','cluster'], opacity=.9,
            color_continuous_scale='Viridis')
        fig.update_layout(height=480, clickmode='event+select', dragmode='pan')
        trace_keys = [[str(row[0]) for row in trace.customdata] for trace in fig.data]
        chart_key = f'population_{result_directory}_{xaxis}_{yaxis}_{color}'
        st.plotly_chart(fig, width='stretch', on_select=lambda: on_population_select(chart_key, trace_keys),
                        selection_mode=('points','box','lasso'), key=chart_key)
    else:
        st.info('These objects have no coordinates for this plot. They can still be inspected below.')
    options = subset.object_key.tolist()
    if st.session_state.get('object_choice') not in options:
        st.session_state['object_choice'] = options[0]
    index = subset.set_index('object_key')
    key = st.selectbox('Selected mitochondrion (or click a plotted point)', options, key='object_choice',
                       format_func=lambda k:f"{index.loc[k, 'sample_id']} | label {index.loc[k, 'label_id']}")
    row = index.loc[key]
    st.write('Assignment:', row.cluster, ' | QC:', str(row.get('qc_flags', '')))
    st.dataframe(row[FEATURES].rename('Saved feature value').to_frame(), width='stretch')
    source_path = Path(str(row.path))
    if not source_path.is_file():
        st.warning(f'Source TIFF not found: {source_path}. Restore its recorded path to inspect geometry.')
        return
    spacing = tuple(float(row[k]) for k in ('z_um','y_um','x_um'))
    source_modified = source_path.stat().st_mtime_ns
    budget = st.select_slider('Interactive preview voxel budget', options=[250_000, 1_000_000, 2_000_000, 5_000_000],
                              value=2_000_000, format_func=lambda n:f'{n/1_000_000:g} million')
    preview_settings = {**args, '_preview_max_voxels':budget}
    with st.spinner('Loading this instance and reproducing the saved-run skeleton...'):
        baseline = cached_preview(str(source_path), int(row.label_id), spacing,
                                   json.dumps(preview_settings, sort_keys=True), source_modified)
    preview_notice(baseline, 'Baseline')
    st.caption('Baseline is recomputed from the recorded run settings and current source TIFF. '
               'Results and source files are never overwritten by previews.')
    stage = st.selectbox('Skeleton stage to display', ['kept','pruned','raw','backbone'])
    mask_view = st.selectbox('Mask to display', ['mask','original','skeleton_source'],
                             format_func=lambda v: {'mask':'Retained morphology mask', 'original':'Original label',
                                                   'skeleton_source':'Conditioned skeleton source'}[v])
    with st.form('compare_preview'):
        st.write('Compare alternative skeleton settings on this object')
        a, b, c = st.columns(3)
        method = a.selectbox('Preview method', ['lee','teasar'], index=0 if args.get('skeleton_method','lee') == 'lee' else 1)
        sigma = b.number_input('Preview smoothing sigma (um)', min_value=0., value=float(args.get('skeleton_smoothing_um',0.)), step=.01)
        terminal = c.number_input('Preview terminal pruning (um)', min_value=0., value=float(args.get('min_terminal_length',1.)), step=.05)
        a, b, c = st.columns(3)
        fill = a.checkbox('Preview: fill enclosed cavities', bool(args.get('skeleton_fill_cavities',False)))
        scale = b.number_input('Preview TEASAR scale', min_value=.01, value=1.5)
        const = c.number_input('Preview TEASAR constant (um)', min_value=0., value=.05, step=.01)
        compare = st.form_submit_button('Compute comparison')
    identity = (result_directory, key, budget)
    if compare:
        settings = {**preview_settings, 'skeleton_method':method, 'skeleton_smoothing_um':sigma,
                    'skeleton_fill_cavities':fill, 'min_terminal_length':terminal,
                    'teasar_scale':scale, 'teasar_const_um':const}
        with st.spinner('Computing comparison...'):
            comparison = cached_preview(str(source_path), int(row.label_id), spacing,
                                        json.dumps(settings, sort_keys=True), source_modified)
        st.session_state['comparison'] = (identity, comparison, settings)
    stored = st.session_state.get('comparison')
    comparison = stored[1] if stored and stored[0] == identity else None
    a, b = st.columns(2)
    a.write('Baseline preview (saved-run settings)')
    baseline_figure = view3d(baseline[mask_view], baseline[stage], baseline['preview_info']['display_spacing_um'])
    baseline_figure.update_layout(meta={'object_key':key, 'sample_id':str(row.sample_id), 'label_id':int(row.label_id)})
    a.plotly_chart(baseline_figure, width='stretch', key=f'baseline3d_{result_directory}_{key}')
    if comparison is not None:
        b.write('Comparison preview — not used in the saved PCA')
        preview_notice(comparison, 'Comparison')
        b.plotly_chart(view3d(comparison[mask_view], comparison[stage], comparison['preview_info']['display_spacing_um']),
                       width='stretch', key=f'comparison3d_{result_directory}_{key}')
        keys = ['skeleton_length_um','branch_count','branch_point_count','endpoint_count',
                'graph_cycle_rank','closed_loop_count','skeleton_retained_fraction','skeleton_source_changed_voxels']
        st.dataframe({'Baseline':{k:baseline['metrics'].get(k) for k in keys},
                      'Preview':{k:comparison['metrics'].get(k) for k in keys}}, width='stretch')
    else:
        b.info('Compute a comparison to inspect methods side by side.')
    st.caption('Graph cycle rank counts independent cycles in the digital Skan graph; '
               'digital adjacency cycles do not necessarily represent anatomical loops. '
               'TEASAR is rasterized before measurement and is not guaranteed cycle-free.')
    shown = comparison or baseline
    z = st.slider('Z slice through selected object', 0, shown['mask'].shape[0]-1,
                   shown['mask'].shape[0]//2) if shown['mask'].shape[0] > 1 else 0
    rgb = np.repeat(shown['mask'][z, :, :, None].astype(float), 3, axis=2) * .65
    rgb[shown[stage][z]] = [1., .15, .1]
    st.image(rgb, caption=f'XY slice {z}: retained mask gray, {stage} skeleton red', width=500)
    with st.expander('Filtered measurements and QC table'):
        st.dataframe(subset.drop(columns='object_key'), width='stretch')
    st.download_button('Download filtered measurements', subset.drop(columns='object_key').to_csv(index=False),
                        file_name='mitotyping_filtered.csv', mime='text/csv')


def standalone_preview_panel():
    st.subheader('Inspect a mask before launching a batch')
    previous = st.session_state.get('standalone_preview')
    if previous is not None and 'preview_info' not in previous[0]:
        del st.session_state['standalone_preview']
        st.info('The preview format was updated; recompute this mask preview.')
    with st.form('standalone_preview_form'):
        path = st.text_input('Instance-label TIFF to preview', str(ROOT / 'app_demo/labels/demo_branching_8.tif'))
        a, b, c, d = st.columns(4)
        label = a.number_input('Label ID', min_value=1, value=1)
        z = b.number_input('Preview Z spacing (um)', min_value=.000001, value=.05, format='%.6f')
        y = c.number_input('Preview Y spacing (um)', min_value=.000001, value=.05, format='%.6f')
        x = d.number_input('Preview X spacing (um)', min_value=.000001, value=.05, format='%.6f')
        a, b, c = st.columns(3)
        method = a.selectbox('Pre-run skeleton method', ['lee','teasar'])
        sigma = b.number_input('Pre-run smoothing sigma (um)', min_value=0., value=0., step=.01)
        terminal = c.number_input('Pre-run terminal pruning (um)', min_value=0., value=0., step=.05)
        a, b, c = st.columns(3)
        fill = a.checkbox('Pre-run fill enclosed cavities', False)
        scale = b.number_input('Pre-run TEASAR scale', min_value=.01, value=1.5)
        const = c.number_input('Pre-run TEASAR constant (um)', min_value=0., value=.05, step=.01)
        submitted = st.form_submit_button('Preview this mask')
    if submitted:
        try:
            source = Path(path).expanduser().resolve()
            settings = dict(skeleton_method=method, skeleton_smoothing_um=sigma, min_terminal_length=terminal,
                            skeleton_fill_cavities=fill, teasar_scale=scale, teasar_const_um=const)
            spacing = (z,y,x)
            with st.spinner('Generating skeleton preview...'):
                data = cached_preview(str(source), int(label), spacing, json.dumps(settings,sort_keys=True), source.stat().st_mtime_ns)
            st.session_state['standalone_preview'] = (data,spacing,settings,str(source),int(label))
        except (ValueError, OSError, RuntimeError) as error:
            st.error(str(error))
    if 'standalone_preview' in st.session_state:
        data,spacing,settings,path,label = st.session_state['standalone_preview']
        preview_notice(data, 'Pre-run preview')
        spacing = data['preview_info']['display_spacing_um']
        st.caption(f'Preview: {path} | label {label} | {settings}. No batch results are changed.')
        a,b = st.columns(2)
        a.write('Initial skeleton')
        a.plotly_chart(view3d(data['mask'],data['raw'],spacing),width='stretch',key='standalone_raw')
        b.write('Retained skeleton')
        b.plotly_chart(view3d(data['mask'],data['kept'],spacing),width='stretch',key='standalone_kept')
        with st.expander('Preview measurements and fragment audit'):
            st.json({**data['metrics'], **data['audit']})
    st.caption('Smoothing and cavity filling affect the skeleton source only. '
               'Cavity filling does not necessarily remove through-holes. Neither method guarantees artifact-free topology.')


run_tab, explore_tab, preview_tab = st.tabs(['Configure & run', 'Explore & inspect', 'Preview before run'])
with run_tab:
    config_panel()
with explore_tab:
    directory = st.text_input('Existing analysis output folder',
        value=str(ROOT / 'app_demo' / 'analysis'), key='results_path')
    try:
        file = Path(directory).expanduser().resolve() / 'assignments.csv'
        if file.is_file():
            if 'app_demo' in file.parts:
                st.info('Synthetic interface demo. Select your actual analysis folder to explore biological data.')
            frame, metadata = cached_results(str(file.parent), file.stat().st_mtime_ns)
            st.caption(f'{len(frame):,} objects · source: {file.parent}')
            inspect(frame, metadata, str(file.parent))
        else:
            st.info('Choose a completed analysis folder containing assignments.csv.')
    except Exception as error:
        st.error(f'Could not inspect results: {error}')
        with st.expander('Error details'):
            st.exception(error)
with preview_tab:
    standalone_preview_panel()
