"""Samples that finish at staggered times; listed ids error on their first try.

For live-testing Hawk's eval-set status (METR/hawk#3007). No model calls.
"""

import asyncio
import pathlib

import inspect_ai
import inspect_ai.dataset
import inspect_ai.scorer
import inspect_ai.solver
import inspect_ai.util

_COMPOSE = pathlib.Path(__file__).parent / "compose"
_SANDBOXES = ("none", "fast", "slow")

# Tries per (sample id, epoch) in this runner process. Inspect's eval_set retries a
# failed task in the same process, so a sample's re-run sees its second try here.
_TRIES: dict[tuple[str, int], int] = {}


@inspect_ai.solver.solver
def wait_or_fail(
    base_seconds: float,
    step_seconds: float,
    fail_ids: list[str],
    rerun_seconds: float,
    use_sandbox: bool,
) -> inspect_ai.solver.Solver:
    async def solve(
        state: inspect_ai.solver.TaskState, generate: inspect_ai.solver.Generate
    ) -> inspect_ai.solver.TaskState:
        del generate  # deterministic: no model call
        key = (str(state.sample_id), state.epoch)
        _TRIES[key] = _TRIES.get(key, 0) + 1
        if use_sandbox:
            await inspect_ai.util.sandbox().exec(["true"], timeout=60)
        if key[0] in fail_ids and _TRIES[key] == 1:
            await asyncio.sleep(5)
            raise RuntimeError(f"staggered: planned first-try error, sample {key[0]} epoch {key[1]}")
        if _TRIES[key] > 1:
            seconds = rerun_seconds
        else:
            seconds = base_seconds + step_seconds * (int(key[0]) - 1)
        await asyncio.sleep(seconds)
        state.output.completion = "DONE"
        state.completed = True
        return state

    return solve


@inspect_ai.task
def staggered(
    samples: int = 6,
    base_seconds: float = 20,
    step_seconds: float = 10,
    fail_ids: str = "",
    rerun_seconds: float = 180,
    sandbox: str = "fast",
) -> inspect_ai.Task:
    """Sample i (1-based) waits base + step*(i-1) s; ids in fail_ids error once first."""
    if sandbox not in _SANDBOXES:
        raise ValueError(f"sandbox must be one of {_SANDBOXES}, not {sandbox!r}")
    spec = None if sandbox == "none" else ("docker", str(_COMPOSE / f"staggered_{sandbox}.compose.yaml"))
    fails = [s.strip() for s in fail_ids.split(",") if s.strip()]
    return inspect_ai.Task(
        dataset=[
            inspect_ai.dataset.Sample(id=i, input="wait", target="DONE", sandbox=spec)
            for i in range(1, samples + 1)
        ],
        solver=wait_or_fail(base_seconds, step_seconds, fails, rerun_seconds, spec is not None),
        scorer=inspect_ai.scorer.includes(),
    )
