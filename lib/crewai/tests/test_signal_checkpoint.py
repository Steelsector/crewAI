"""Regression coverage for signal delivery during an executor submission."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest


@pytest.mark.skipif(
    os.name != "posix" or sys.implementation.name != "cpython",
    reason="Exercises a real POSIX signal and CPython executor shutdown lock",
)
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_signal_checkpoint_does_not_reenter_executor_lock(
    tmp_path: Path, signal_name: str
) -> None:
    script = textwrap.dedent(
        """
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        import os
        from pathlib import Path
        import signal
        import sys
        import threading

        from crewai import Flow
        from crewai.flow.flow import start
        from crewai.state.checkpoint_config import CheckpointConfig

        location = Path(sys.argv[1])
        signum = getattr(signal, sys.argv[2])

        def original_handler(received, frame):
            assert threading.current_thread() is threading.main_thread()
            assert received == signum
            assert list(location.rglob("*.json")), "checkpoint missing before chaining"
            (location.parent / "chained").write_text(str(received))
            if received == signal.SIGTERM:
                raise SystemExit(128 + received)

        signal.signal(signum, original_handler)

        class SignalFlow(Flow):
            @start()
            async def step(self):
                class SignalExecutor(ThreadPoolExecutor):
                    def _adjust_thread_count(self):
                        # submit() owns the real CPython shutdown lock here.
                        os.kill(os.getpid(), signum)
                        super()._adjust_thread_count()

                with SignalExecutor(max_workers=1) as executor:
                    executor.submit(lambda: None).result()
                await asyncio.sleep(0)

        SignalFlow(checkpoint=CheckpointConfig(
            location=str(location), on_events=[sys.argv[2]],
        )).kickoff()
        """
    )
    home = tmp_path / "home"
    home.mkdir()
    location = tmp_path / "checkpoints"
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, str(location), signal_name],
        cwd=tmp_path,
        env={
            "HOME": str(home),
            "PATH": os.environ.get("PATH", ""),
            "CREWAI_DISABLE_TELEMETRY": "true",
            "CREWAI_TRACING_ENABLED": "false",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    signum = getattr(signal, signal_name)
    expected_exit = 128 + signum if signal_name == "SIGTERM" else 0
    assert result.returncode == expected_exit, result.stdout + result.stderr
    assert (tmp_path / "chained").read_text() == str(signum)
    saved = list(location.rglob("*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["trigger"] == signal_name



@pytest.mark.skipif(os.name != "posix", reason="Exercises a real POSIX signal")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGINT"])
def test_shutdown_checkpoint_when_async_step_blocks_loop(
    tmp_path: Path, signal_name: str
) -> None:
    script = textwrap.dedent(
        """
        from pathlib import Path
        import signal
        import sys
        import threading
        import time

        from crewai import Flow
        from crewai.flow.flow import start
        from crewai.state.checkpoint_config import CheckpointConfig

        location = Path(sys.argv[1])
        signum = getattr(signal, sys.argv[2])

        def original_handler(received, frame):
            assert threading.current_thread() is threading.main_thread()
            assert received == signum
            assert list(location.rglob("*.json")), "checkpoint missing before chaining"
            (location.parent / "chained").write_text(str(received))
            raise SystemExit(128 + received)

        signal.signal(signum, original_handler)

        class SignalFlow(Flow):
            @start()
            async def step(self):
                (location.parent / "ready").touch()
                time.sleep(20)

        SignalFlow(checkpoint=CheckpointConfig(
            location=str(location), on_events=[sys.argv[2]],
        )).kickoff()
        """
    )
    home = tmp_path / "home"
    home.mkdir()
    location = tmp_path / "checkpoints"
    signum = getattr(signal, signal_name)
    with subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", script, str(location), signal_name],
        cwd=tmp_path,
        env={
            "HOME": str(home),
            "PATH": os.environ.get("PATH", ""),
            "CREWAI_DISABLE_TELEMETRY": "true",
            "CREWAI_TRACING_ENABLED": "false",
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            deadline = time.monotonic() + 15
            while not (tmp_path / "ready").exists():
                assert process.poll() is None, "child exited before entering the step"
                assert time.monotonic() < deadline, "child did not enter the step"
                time.sleep(0.01)
            process.send_signal(signum)
            stdout, stderr = process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)

    assert process.returncode == 128 + signum, stdout + stderr
    assert (tmp_path / "chained").read_text() == str(signum)
    saved = list(location.rglob("*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["trigger"] == signal_name
