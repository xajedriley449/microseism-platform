"""项目根目录：python stage08_speedup/run_fast.py all"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-mb', type=int, default=1024)
    parser.add_argument('--no-prefetch', action='store_true')
    parser.add_argument('--root', type=Path)
    args, remaining = parser.parse_known_args()
    root = (args.root or Path(__file__).resolve().parent.parent).resolve()
    if args.cache_mb < 1:
        parser.error('--cache-mb 必须大于 0')
    with Path(__file__).with_name('compatibility.json').open(encoding='utf-8') as f:
        expected = json.load(f)
    for relative, digest in expected.items():
        p = root / relative
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise RuntimeError('此补丁未验证当前版本，停止运行；文件：' + str(p))
    sys.path.insert(0, str(root / 'stage08_selection'))
    from bootstrap08 import setup
    setup(root)
    import workflow08
    from runtime_fast import accelerated
    original = workflow08.Context
    class FastContext(original):
        def execute(self):
            with accelerated(self, args.cache_mb, not args.no_prefetch):
                super().execute()
    workflow08.Context = FastContext
    # 保留原 run.py 的锁、测试、断点、异常打包与正式报告逻辑。
    import importlib.util
    spec = importlib.util.spec_from_file_location('stage08_original_entry', root / 'stage08_selection/run.py')
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    os.environ['STAGE08_PROJECT_ROOT'] = str(root)
    sys.argv = [str(root / 'stage08_selection/run.py'), *remaining, '--root', str(root)]
    entry.main()


if __name__ == '__main__':
    main()
