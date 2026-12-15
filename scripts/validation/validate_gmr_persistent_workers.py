"""Small stdlib check for persistent GMR pooling and serialized admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.agent import SourceAdapterAgent
from source_adapter.diffusion.gmr_retarget import _GMRWorkerPool


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        worker = Path(tmp) / "worker.py"
        worker.write_text(
            "import json,os,sys,time\n"
            "for line in sys.stdin:\n"
            " p=json.loads(line)\n"
            " if p.get('command')=='close': break\n"
            " time.sleep(p.get('delay',0))\n"
            " print(json.dumps({'status':'ok','pid':os.getpid()}),flush=True)\n",
            encoding="utf-8",
        )
        pool = _GMRWorkerPool([sys.executable, str(worker)], 2)
        with ThreadPoolExecutor(max_workers=2) as executor:
            rows = list(executor.map(pool.run, [{"delay": 0.05}] * 4))
        pool.close()
        assert len({row["pid"] for row in rows}) == 2

    class FakeOnboarding:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.active = 0
            self.max_active = 0
            self.finalized = []

        def prepare_onboarding(self, path, **_kwargs):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.03)
            with self.lock:
                self.active -= 1
            return path

        def finalize_onboarding(self, prepared):
            self.finalized.append(prepared)
            return prepared

    agent = SourceAdapterAgent.__new__(SourceAdapterAgent)
    agent.qpos = FakeOnboarding()
    resources = [Path(str(index)) for index in range(6)]
    results = agent._adapt_amass_tree_parallel(resources, force=True, workers=2)
    assert results == resources
    assert agent.qpos.max_active == 2
    assert agent.qpos.finalized == resources

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "amass"
        root.mkdir()
        first = root / "a_stageii.npz"
        second = root / "b_stageii.npz"
        first.touch()
        second.touch()
        resume_agent = SourceAdapterAgent.__new__(SourceAdapterAgent)
        resume_agent.qpos = type("Qpos", (), {"conversion_workers": 1})()
        resume_agent.adapt = lambda _kind, **kwargs: Path(kwargs["path"]).name
        assert resume_agent.adapt_tree(root, start_after=first) == [second.name]
    print("Persistent GMR worker validation passed.")


if __name__ == "__main__":
    main()
