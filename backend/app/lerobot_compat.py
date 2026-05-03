from __future__ import annotations

import sys
import types
from pathlib import Path


def install_lerobot_import_guards() -> None:
    """Keep LeRobot 0.5.x policy imports focused on the requested policy.

    LeRobot 0.5.1 imports `lerobot.policies.groot` from `lerobot.policies.__init__`.
    The Groot package eagerly imports its modeling module, whose GR00T config trips a
    Python 3.12 dataclass field-order error before PI0/PI05/SmolVLA can be loaded.
    The app does not use Groot, so we pre-register the package shell and still allow
    `lerobot.policies.groot.configuration_groot` to import normally when factory.py
    asks for GrootConfig.
    """

    if "lerobot.policies.groot" in sys.modules:
        return

    try:
        import lerobot
    except Exception:
        return

    lerobot_root = Path(getattr(lerobot, "__file__", "")).parent
    groot_path = lerobot_root / "policies" / "groot"
    if not groot_path.exists():
        return

    module = types.ModuleType("lerobot.policies.groot")
    module.__path__ = [str(groot_path)]  # type: ignore[attr-defined]
    module.__package__ = "lerobot.policies.groot"
    module.__file__ = str(groot_path / "__init__.py")
    sys.modules["lerobot.policies.groot"] = module
