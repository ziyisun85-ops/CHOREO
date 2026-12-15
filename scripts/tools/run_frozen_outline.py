"""Execute the frozen outline runner and mainline modules from a run snapshot."""
from pathlib import Path
import importlib.util
import sys

from run_frozen_assignment import FrozenFinder, FrozenLoader

root = Path(__file__).resolve().parents[2]
out = Path(sys.argv[sys.argv.index("--output-dir") + 1]).resolve()
snapshot = out / "source_snapshot"
sys.path.insert(0, str(root))
sys.meta_path.insert(0, FrozenFinder(root, snapshot))
helper = root / "scripts/tools/preflight_experimental_outline.py"
spec = importlib.util.spec_from_file_location("scripts.tools.preflight_experimental_outline", helper,
    loader=FrozenLoader(helper, snapshot / "scripts/tools/preflight_experimental_outline.py"))
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
original = root / "scripts/tools/run_outline_study.py"
frozen = snapshot / "scripts/tools/run_outline_study.py"
exec(compile(frozen.read_bytes(), str(original), "exec"), {"__name__": "__main__", "__file__": str(original)})
