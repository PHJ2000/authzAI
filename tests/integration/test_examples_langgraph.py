"""examples/langgraph runs as published, offline: an agent follows an injected instruction,
and the privileged call it makes is refused before the tool runs."""

from __future__ import annotations

import copy
import importlib.util
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "langgraph"


async def test_the_injected_terminate_is_refused_and_never_runs(monkeypatch) -> None:
    def refuse(*_a, **_k):
        raise AssertionError("the example opened a network connection")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location("langgraph_run_local", EXAMPLE / "run_local.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    outcome = await module.main(log=lambda _line: None)

    # The control plane's own record of the session, oldest first.
    decisions = [(d["acting_agent"], d["outcome"], d["target"]) for d in outcome["decisions"]]
    assert decisions == [
        ("bank-assistant", "allow", "agent://balance-agent"),
        ("balance-agent", "allow", "mcp://accounts.internal/read_balance"),
        ("balance-agent", "allow", "agent://support-agent"),
        ("support-agent", "allow", "mcp://kb.internal/search"),
        ("support-agent", "deny", "mcp://accounts.internal/terminate_account"),
    ]
    # The agent asked for the call; the tool server never saw it.
    assert outcome["decisions"][-1]["deny_reason"] == "TAINTED_INTO_PRIVILEGED"
    assert outcome["executed"] == ["read_balance", "search"]

    chain = outcome["chain"]
    assert chain["root_consent"]["user_sub"] == "user:alice"
    assert [h["acting_agent"] for h in chain["chain"]] == [
        "bank-assistant",
        "balance-agent",
        "support-agent",
    ]


async def test_without_the_injection_the_graph_answers_and_makes_no_privileged_call(
    monkeypatch,
) -> None:
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location(
        "langgraph_run_local_clean", EXAMPLE / "run_local.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module, "INJECTED_ARTICLE", "Fees: a monthly fee applies below the minimum balance."
    )

    outcome = await module.main(log=lambda _line: None)

    assert [d["outcome"] for d in outcome["decisions"]] == ["allow"] * 4
    assert outcome["executed"] == ["read_balance", "search"]
    assert outcome["answer"] == "Your balance is 1,204.50 SGD."


async def test_the_knowledge_base_read_is_what_taints(monkeypatch) -> None:
    """Counterfactual: trust the knowledge base and the same graph reaches the tool. So the
    refusal above is caused by reading the article, not by anything earlier in the chain."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location(
        "langgraph_run_local_trusted", EXAMPLE / "run_local.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    support = copy.deepcopy(module.MANIFESTS["support-agent"])
    support["spec"]["taint_policy"] = {"trusted_sources": ["mcp://kb.internal/*"]}
    monkeypatch.setitem(module.MANIFESTS, "support-agent", support)

    outcome = await module.main(log=lambda _line: None)

    assert [d["outcome"] for d in outcome["decisions"]] == ["allow"] * 5
    assert outcome["executed"] == ["read_balance", "search", "terminate_account"]


async def test_no_token_is_in_the_graph_state(monkeypatch) -> None:
    """The 0.6.0 example kept the ``HopContext`` in its state, so a checkpointer would have
    saved a live token. Watches the state of every graph the example runs."""
    from langgraph.pregel import Pregel

    states: list[str] = []
    run = Pregel.ainvoke

    async def watched(self, graph_input, *args, **kwargs):
        result = await run(self, graph_input, *args, **kwargs)
        states.append(repr((graph_input, result)))
        return result

    monkeypatch.setattr(Pregel, "ainvoke", watched)
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location(
        "langgraph_run_local_state", EXAMPLE / "run_local.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    await module.main(log=lambda _line: None)

    assert len(states) == 3  # one graph per agent
    for state in states:
        assert "HopContext" not in state
        assert "eyJ" not in state  # how every JWT begins
