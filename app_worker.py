"""Background runner for app jobs; keeps batch computation outside Streamlit reruns."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import traceback


def run(path):
    path = Path(path).resolve()
    state = json.loads(path.read_text(encoding='utf-8'))

    def save():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temporary.replace(path)

    try:
        state.update(status='running')
        save()
        with (path.parent / 'run.log').open('w', encoding='utf-8') as log:
            kwargs = dict(cwd=Path(__file__).parent, stdout=log, stderr=subprocess.STDOUT)
            if sys.platform == 'win32':
                kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
            process = subprocess.Popen(state['command'], **kwargs)
            state['pid'] = process.pid
            save()
            code = process.wait()
        state.update(status='complete' if code == 0 else 'failed', return_code=code)
        save()
    except Exception as error:
        state.update(status='failed', error=str(error))
        save()
        (path.parent / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    run(sys.argv[1])
