from __future__ import annotations

import importlib
import json
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache

import torch

from .schemas import EnvCheck


@dataclass(frozen=True)
class ModuleProbe:
    name: str
    import_name: str | None = None
    required: bool = True


PROBES = [
    ModuleProbe("python", required=True),
    ModuleProbe("torch", required=True),
    ModuleProbe("torchvision.transforms.v2", required=True),
    ModuleProbe("lerobot", required=True),
    ModuleProbe("lerobot policies", required=True),
    ModuleProbe("peft", required=True),
    ModuleProbe("num2words", required=True),
    ModuleProbe("huggingface_hub", required=False),
    ModuleProbe("fastapi", required=False),
    ModuleProbe("opencv", "cv2", required=False),
    ModuleProbe("pandas", required=False),
]


def _module_version(module: object) -> str | None:
    return getattr(module, "__version__", None)


@lru_cache(maxsize=1)
def check_environment() -> list[EnvCheck]:
    checks: list[EnvCheck] = []
    for probe in PROBES:
        if probe.name == "python":
            import sys

            checks.append(EnvCheck(name="python", ok=True, version=sys.version.split()[0]))
            continue
        if probe.name == "lerobot policies":
            checks.append(_probe_lerobot_policies())
            continue

        import_name = probe.import_name or probe.name
        try:
            module = importlib.import_module(import_name)
            checks.append(EnvCheck(name=probe.name, ok=True, version=_module_version(module)))
        except Exception as exc:  # noqa: BLE001 - diagnostics should preserve import failure text.
            checks.append(EnvCheck(name=probe.name, ok=False, detail=f"{type(exc).__name__}: {exc}"))

    try:
        cuda_ok = bool(torch.cuda.is_available())
        detail = None
        if cuda_ok:
            detail = torch.cuda.get_device_name(0)
        checks.append(EnvCheck(name="cuda", ok=cuda_ok, version=torch.version.cuda, detail=detail))
    except Exception as exc:  # noqa: BLE001
        checks.append(EnvCheck(name="cuda", ok=False, detail=f"{type(exc).__name__}: {exc}"))

    return checks


def _probe_lerobot_policies() -> EnvCheck:
    code = r"""
import json
import pathlib
import sys
import types

try:
    import lerobot
    groot_path = pathlib.Path(lerobot.__file__).parent / "policies" / "groot"
    if groot_path.exists():
        module = types.ModuleType("lerobot.policies.groot")
        module.__path__ = [str(groot_path)]
        module.__package__ = "lerobot.policies.groot"
        module.__file__ = str(groot_path / "__init__.py")
        sys.modules["lerobot.policies.groot"] = module

    from lerobot.policies.factory import get_policy_class
    names = ["pi0", "pi05", "smolvla"]
    resolved = [get_policy_class(name).__name__ for name in names]
    print(json.dumps({"ok": True, "detail": ", ".join(resolved)}))
except BaseException as exc:
    print(json.dumps({"ok": False, "detail": f"{type(exc).__name__}: {exc}"}))
    raise SystemExit(1)
"""
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return EnvCheck(name="lerobot policies", ok=False, detail=f"{type(exc).__name__}: {exc}")

    detail = (completed.stdout or completed.stderr).strip()
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        return EnvCheck(name="lerobot policies", ok=bool(payload["ok"]), detail=payload.get("detail"))
    except Exception:
        return EnvCheck(name="lerobot policies", ok=completed.returncode == 0, detail=detail[:500] or None)


def dependency_errors_for_real_models() -> list[str]:
    errors = []
    for check in check_environment():
        if check.name in {"torch", "torchvision.transforms.v2", "lerobot", "lerobot policies", "peft", "num2words"} and not check.ok:
            errors.append(f"{check.name}: {check.detail or 'missing'}")
    return errors
