from pathlib import Path
import os,sys

def setup(root=None):
    root=Path(root or os.environ.get('STAGE07_PROJECT_ROOT') or Path(__file__).resolve().parent.parent).resolve()
    code=root/'stage06_models'
    if not (code/'model.py').exists():raise FileNotFoundError(f'找不到{code}。stage07_refinement需与已有stage06_models并列。')
    sys.path.insert(0,str(code))
    return root
