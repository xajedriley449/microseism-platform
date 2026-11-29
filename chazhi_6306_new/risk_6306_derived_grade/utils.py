from pathlib import Path
from ._base.utils import *
from ._base.utils import safe_output as base_safe_output


def safe_output(out, project):
    out = base_safe_output(out, project)
    package = Path(__file__).resolve().parent
    require(out != package and package not in out.parents and out not in package.parents,
            'Output overlaps the installed package')
    return out
