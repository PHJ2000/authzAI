# Protect your own MCP server

```bash
pip install 'authzai[examples]'
python examples/mcp-server/run_local.py
```

If you own an MCP server, you do not need the agents that call it to cooperate. You can
require that every tool call carries an Agentic Auth grant, and refuse the call before the
tool runs. `server.py` shows how: one middleware on an ordinary `MCPServer` from the
official MCP Python SDK.

`run_local.py` enrolls an agent and has it call the server through the official MCP client
seven times, with and without the right credentials:

```text
1. read_balance, no grant                     not admitted: GRANT_MISSING
2. read_balance, its grant                    acc-1: 1,204.50 SGD
3. read_balance, stolen grant                 not admitted: IDENTITY_MISSING
4. terminate_account, read_balance's grant    not admitted: GRANT_TARGET_MISMATCH
5. terminate_account, other arguments         not admitted: TXN_PARAMS_MISMATCH
6. terminate_account, bound arguments         acc-1: terminated (customer request)
7. terminate_account, same token again        not admitted: TXN_REPLAY
```

| # | What it shows |
|---|---|
| 1 | A call without a grant is refused. |
| 3 | A grant alone is not enough. Without the enrolled agent's signature over it (`Agent-Identity`), a bearer token lifted from a log is refused. |
| 4 | A grant is for one tool. The grant for `read_balance` does not open `terminate_account`. |
| 5 | A privileged call needs a transaction token bound to its exact arguments. Change `account_id` and it is refused. |
| 7 | A transaction token works once. |

## The server side

```bash
pip install 'authzai[mcp]'
```

```python
from agentic_auth.mcp import RequireGrant

server = MCPServer(
    "accounts",
    middleware=[
        RequireGrant(
            verifier,
            server="accounts.internal",
            tools=["read_balance"],
            privileged=["terminate_account"],
        )
    ],
)
```

`RequireGrant` runs `Verifier.admit()` on every `tools/call`, using the HTTP headers and the
call's arguments. A refused call comes back as a tool error that names the failed check, so
the agent, or the model driving it, can see why. A tool in neither list is refused, so
forgetting to classify a tool fails closed.

A grant for `read_balance` here must be for `mcp://accounts.internal/read_balance`. If a
manifest names a tool differently, pass `targets={"read_balance": "mcp://..."}`.

Inside a tool, `current_admission()` says who is calling. Use it for checks a grant does not
make, such as whether the account belongs to the user:

```python
from agentic_auth.mcp import current_admission

grant = current_admission().grant
grant.sub  # "user:alice"
grant.act_chain  # ["user:alice", "agent://account-agent"]
```

It stops working when the call ends, including in background tasks the tool started. Read it in
the tool and pass on what they need.

After `bootstrap()` the verifier works offline against the control plane's published keys and
the agents' pinned identities, with no call back to the control plane per request. In a
deployment, build it with `HttpJwks`, `HttpAnchors` and `RedisReplay` (see
`docs/verifier-library.md`). Give `RedisReplay` a synchronous client with a short timeout,
such as `redis.Redis(host=..., socket_timeout=1)`: it refuses every privileged call if handed
an asyncio one. The example takes its verifier from `cp.verifier()`.

### Before you rely on it

- **Put `RequireGrant` last in the middleware list.** Middleware after it could change the
  call once it has been checked.
- **Install only MCP extensions you trust with your tools.** An extension's own middleware
  always runs after `RequireGrant`, wherever you list it, and can change the tool or its
  arguments.
- **Keep `privileged` in step with your manifests.** A grant does not say whether its tool is
  privileged. A privileged tool listed under `tools` is refused as `TOOL_PRIVILEGE_MISMATCH`
  when the caller sends its transaction token, but a caller that leaves the token out gets
  through on the grant alone.
- **A privileged tool cannot pause to ask the user for input.** The client would call it again
  with a transaction token that is already spent, so the call ends as
  `PRIVILEGED_TOOL_PAUSED`. Whatever the tool did before the pause has happened. Ask before
  the privileged call, or split the tool in two.
- **Only tool calls are checked.** Resources, prompts and methods added by extensions pass
  through.
- **It needs HTTP.** Over stdio there are no headers to carry a grant, so every tool call is
  refused.
- **It cannot share a server with the SDK's own OAuth token check.** Both read the
  `Authorization` header. For MCP clients that sign in with OAuth, use the connector proxy
  shown in `examples/mcp-oauth`.
- It needs `mcp` 2.4 or later. The SDK calls its middleware interface provisional, so
  `authzai[mcp]` stays below `mcp` 3 and is tested against the oldest and newest 2.x.

## The agent side

The agent narrows the user's consent to one grant per tool call with
`client.authorize(...)`. A privileged call passes `params=` so the grant comes with a
transaction token bound to those arguments. `GrantHeaders`, a small `httpx2.Auth`, puts
the current grant's headers on the MCP client's requests.

## How this differs from `examples/mcp-oauth`

`mcp-oauth` puts the Agentic Auth connector proxy in front of a tool server you do not
modify, for an MCP client that knows nothing about Agentic Auth. This example is the
other boundary: you own the server, and it verifies grants itself.

**Embedded mode is for development and testing only.**
`tests/integration/test_examples_mcp_server.py` runs this example as published, offline.
