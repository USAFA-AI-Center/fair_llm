"""Source contract for demos/demo_token_cost_budgeting.py."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "demos" / "demo_token_cost_budgeting.py"


def test_demo_cost_gate_allows_one_settlement_window():
    """Demo ceiling must sit above one call and below two; no SystemExit.

    Teaching settlement requires the first model call to run and settle from
    Usage before a later refusal. A 0.01 USD ceiling with 0.001/token rates
    refuses before transport. Chassis also rejects untyped SystemExit.
    """
    source = DEMO.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(DEMO))
    raises_system_exit = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc
            if isinstance(exc, ast.Call):
                func = exc.func
                name = (
                    func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                )
                if name == "SystemExit":
                    raises_system_exit = True
    assert raises_system_exit is False, "demo must exit normally (no SystemExit)"

    # Ceiling literal 0.01 with high rates is the known refuse-before-answer shape.
    assert "session_usd_ceiling=0.01" not in source, (
        "session ceiling 0.01 refuses the first real prompt; set it above one "
        "call estimate and below two so settlement is visible"
    )
    assert re.search(r"session_usd_ceiling\s*=\s*0\.5\b", source), (
        "expected a 0.5 USD session ceiling (above one ~0.35 estimate, below two)"
    )
    # Events must be observed on the bus that actually receives them.
    assert "agent.events.subscribe(BudgetExceededEvent" in source
    assert "BudgetExceededEvent count=" in source
    assert "settled spend after first call=" in source
