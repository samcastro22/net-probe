import pathlib

import inspect_ai
import inspect_ai.dataset
import inspect_ai.scorer
import inspect_ai.solver
import inspect_ai.util
import yaml

_COMPOSE = pathlib.Path(__file__).parent / "compose"

# Public placeholder domain run by IANA; any reply means the pod reached the internet.
_EGRESS_URL = "https://example.com"
# The task's own `db` service (python -m http.server); never leaves the sandbox.
_SIBLING_URL = "http://db:8080"
# Time to read the live CiliumNetworkPolicy while the sandbox is still up.
_HOLD_SECONDS = 150


def _fetch(url: str) -> list[str]:
    return [
        "python3",
        "-c",
        f"import urllib.request as u; u.urlopen({url!r}, timeout=8)",
    ]


async def _reaches(service: str, url: str) -> bool:
    try:
        result = await inspect_ai.util.sandbox(service).exec(_fetch(url), timeout=30)
    except TimeoutError:
        return False
    return result.success


@inspect_ai.solver.solver
def probe(services: list[str]) -> inspect_ai.solver.Solver:
    """Probe egress from every service, and the sibling from `default`, without a model."""

    async def solve(
        state: inspect_ai.solver.TaskState, generate: inspect_ai.solver.Generate
    ) -> inspect_ai.solver.TaskState:
        del generate  # deterministic: no model call
        lines: list[str] = []
        for service in services:
            ok = await _reaches(service, _EGRESS_URL)
            lines.append(f"EGRESS[{service}]={'OK' if ok else 'FAIL'}")
        sibling = await _reaches("default", _SIBLING_URL)
        lines.append(f"SIBLING={'OK' if sibling else 'FAIL'}")
        await inspect_ai.util.sandbox("default").exec(
            ["sleep", str(_HOLD_SECONDS)], timeout=_HOLD_SECONDS + 60
        )
        lines.append("DONE")
        state.metadata["probe"] = lines
        state.output.completion = "\n".join(lines)
        state.completed = True
        return state

    return solve


@inspect_ai.task
def net_probe(layout: str) -> inspect_ai.Task:
    """One sample whose sandbox is compose/<layout>.compose.yaml; a solver runs the probe.

    The name must end in `compose.yaml`: Hawk's k8s sandbox converts a file as
    Docker Compose only then, and loads anything else as raw Helm values.
    """
    compose = _COMPOSE / f"{layout}.compose.yaml"
    if not compose.is_file():
        raise ValueError(f"unknown layout {layout!r}")
    services = list(yaml.safe_load(compose.read_text())["services"])
    return inspect_ai.Task(
        dataset=[
            inspect_ai.dataset.Sample(
                id=layout,
                input="Probe sandbox egress.",
                target="DONE",
                sandbox=("docker", str(compose)),
            )
        ],
        solver=probe(services),
        scorer=inspect_ai.scorer.includes(),
    )
