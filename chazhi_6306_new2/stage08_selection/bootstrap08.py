from pathlib import Path
import os,sys

def setup(root=None):
    root=Path(root or os.environ.get('STAGE08_PROJECT_ROOT') or Path(__file__).resolve().parent.parent).resolve()
    for folder,required in [('stage06_models','model.py'),('stage07_refinement','rendering.py')]:
        p=root/folder
        if not (p/required).exists():raise FileNotFoundError(f'缺少 {p/required}；stage08_selection需与stage06_models、stage07_refinement并列。')
        if str(p) not in sys.path:sys.path.append(str(p))
    return root
