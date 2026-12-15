"""Load immutable Python source while resolving resources from the real checkout."""
import importlib.abc
import importlib.util
from pathlib import Path
import sys


class FrozenLoader(importlib.abc.Loader):
    def __init__(self, original, snapshot):
        self.original, self.snapshot = original, snapshot

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(self.original)
        exec(compile(self.snapshot.read_bytes(), str(self.original), 'exec'), module.__dict__)


class FrozenFinder(importlib.abc.MetaPathFinder):
    def __init__(self, root, snapshot):
        self.root, self.snapshot = root, snapshot

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] not in {'execution_runtime', 'source_adapter', 'task_plan'}:
            return None
        relative = Path(*fullname.split('.'))
        package = (self.snapshot / relative / '__init__.py').is_file()
        relative = relative / '__init__.py' if package else relative.with_suffix('.py')
        frozen = self.snapshot / relative
        if not frozen.is_file():
            raise ImportError(f'Module absent from frozen study source: {fullname}')
        original = self.root / relative
        return importlib.util.spec_from_file_location(fullname, original,
            loader=FrozenLoader(original, frozen),
            submodule_search_locations=[str(original.parent)] if package else None)


def main():
    # The remaining arguments are the unchanged study CLI, including output-dir.
    root = Path(__file__).resolve().parents[2]
    index = sys.argv.index('--output-dir')
    out = Path(sys.argv[index + 1]).resolve()
    snapshot = out / 'source_snapshot'
    sys.meta_path.insert(0, FrozenFinder(root, snapshot))
    original = root / 'scripts/tools/run_assignment_study.py'
    frozen = snapshot / 'scripts/tools/run_assignment_study.py'
    namespace = dict(__name__='__main__', __file__=str(original))
    exec(compile(frozen.read_bytes(), str(original), 'exec'), namespace)


if __name__ == '__main__':
    main()
