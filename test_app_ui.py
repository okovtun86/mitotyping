"""Run after creating and analyzing app_demo; tests Streamlit without a browser."""
from pathlib import Path
from streamlit.testing.v1 import AppTest


def main():
    root = Path(__file__).resolve().parent
    if not (root / 'app_demo/analysis/assignments.csv').is_file():
        raise RuntimeError('Create app_demo and analyze its manifest first (see README).')
    app = AppTest.from_file(str(root / 'mitotyping_app.py'), default_timeout=120).run()
    # Use the generated demo explicitly, even if biological analyses exist locally.
    app.text_input(key='results_path').set_value(str(root / 'app_demo/analysis')).run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.get('plotly_chart')) >= 2
    x_axis = next(s for s in app.selectbox if s.label == 'Horizontal dimension')
    assert 'volume_um3' in x_axis.options and 'PC1' in x_axis.options
    x_axis.select('volume_um3')
    next(s for s in app.selectbox if s.label == 'Vertical dimension').select('sphericity')
    app.run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    next(b for b in app.button if b.label == 'Preview this mask').click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.get('plotly_chart')) >= 4
    next(s for s in app.selectbox if s.label == 'Preview method').select('teasar')
    next(b for b in app.button if b.label == 'Compute comparison').click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.get('plotly_chart')) >= 5
    next(s for s in app.selectbox if s.label == 'Selected mitochondrion (or click a plotted point)').select('5').run()
    assert app.session_state['object_choice'] == '5'
    assert not app.exception
    assert not app.error
    print('Streamlit smoke checks passed: explorer, pre-run preview, TEASAR comparison and object selection.')


if __name__ == '__main__':
    main()
