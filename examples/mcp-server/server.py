"""An MCP server that admits a tool call only with an Agentic Auth grant.

This is the tool owner's side, and all of it: one middleware on an ordinary ``MCPServer``.
It imports ``agentic_auth.mcp`` and ``agentic_auth.verify`` (``pip install 'authzai[mcp]'``),
nothing from the control plane, and it verifies offline once bootstrapped.

Every ``tools/call`` is checked before the tool runs:

- the grant (``Authorization``) is signed by the control plane, and its audience is this
  exact tool;
- the identity (``Agent-Identity``) is signed by the enrolled agent holding the grant;
- for a privileged tool, the transaction token (``Txn-Token``) is bound to these exact
  arguments and has not been used before.

A refused call does not reach the tool. (One exception: a privileged tool that pauses for input
is stopped at the pause.) It comes back as a tool error naming the check
that failed, so the agent, or the model driving it, can see why. A tool in neither list is
refused too: forgetting to classify a tool fails closed.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from agentic_auth.mcp import RequireGrant
from agentic_auth.verify import Verifier


def build_server(verifier: Verifier) -> MCPServer:
    server = MCPServer(
        "accounts",
        # Leave logging to the application that hosts this server.
        log_level=None,
        middleware=[
            RequireGrant(
                verifier,
                server="accounts.internal",
                tools=["read_balance"],
                privileged=["terminate_account"],
            )
        ],
    )

    @server.tool()
    def read_balance(account_id: str) -> str:
        """The account's current balance."""
        return f"{account_id}: 1,204.50 SGD"

    @server.tool()
    def terminate_account(account_id: str, reason: str) -> str:
        """Close the account. Irreversible."""
        return f"{account_id}: terminated ({reason})"

    return server
