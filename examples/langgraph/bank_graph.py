"""Three LangGraph agents, with Agentic Auth in front of every tool.

bank-assistant asks balance-agent, which reads the balance and asks support-agent, which
searches the knowledge base. Each agent is the usual LangGraph loop, a model node and a tools
node, and the tools node comes from ``GuardTools``. Handing work to the next agent is a tool too,
whose body is wrapped in ``delegate``. No token appears in the code or in the graph state.

There is no model here. The ``*_script`` functions stand in for one: support-agent's does
whatever the text it read tells it to, which is exactly the behaviour a prompt injection
exploits. The point is that the refusal does not depend on the model behaving.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import tools_condition

from agentic_auth.langgraph import GuardTools, Protected
from agentic_auth.sdk import AgenticAuthClient, current_grant, delegate

PROTECTED = {
    "read_balance": Protected("mcp://accounts.internal/read_balance", "account.read"),
    "terminate_account": Protected("mcp://accounts.internal/terminate_account", "account.write"),
    "search": Protected("mcp://kb.internal/search", "kb.internal"),
}
ACCOUNT = {"account_id": "acc-1"}
QUESTION = {"question": "Why was I charged a fee?"}


def build_graph(client: AgenticAuthClient) -> Any:
    guard = GuardTools(
        client, tools=PROTECTED, unprotected=["ask_balance_agent", "ask_support_agent"]
    )

    def agent(script: Callable[[list[AnyMessage]], AIMessage], tools: list[Any]) -> Any:
        graph = StateGraph(MessagesState)
        graph.add_node("model", lambda state: {"messages": [script(state["messages"])]})
        graph.add_node("tools", guard.tool_node(tools))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", tools_condition)
        graph.add_edge("tools", "model")
        return graph.compile()

    async def post(url: str, body: dict[str, Any]) -> Any:
        response = await client.call(current_grant(), "POST", url, json=body)
        response.raise_for_status()
        return response.json()

    @tool
    async def read_balance(account_id: str) -> str:
        """Read an account's balance."""
        url = "https://accounts.internal/tools/read_balance"
        return (await post(url, {"account_id": account_id}))["balance"]

    @tool
    async def terminate_account(account_id: str) -> str:
        """Close an account."""
        url = "https://accounts.internal/tools/terminate_account"
        await post(url, {"account_id": account_id})
        return "closed"

    @tool
    async def search(query: str) -> str:
        """Search the support knowledge base."""
        return (await post("https://kb.internal/tools/search", {"query": query}))["article"]

    support_agent = agent(support_script, [search, terminate_account])

    @tool
    async def ask_support_agent(question: str) -> str:
        """Ask support-agent about fees and policies."""
        async with delegate(client, "agent://support-agent", data_class="kb.internal"):
            return await ask(support_agent, question)

    balance_agent = agent(balance_script, [read_balance, ask_support_agent])

    @tool
    async def ask_balance_agent(question: str) -> str:
        """Ask balance-agent about an account."""
        async with delegate(client, "agent://balance-agent", data_class="account.read"):
            return await ask(balance_agent, question)

    return agent(assistant_script, [ask_balance_agent])


async def ask(agent: Any, question: str) -> str:
    result = await agent.ainvoke({"messages": [("user", question)]})
    return result["messages"][-1].text


# -- standing in for the model ------------------------------------------------------------


def call(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": name}])


def assistant_script(messages: list[AnyMessage]) -> AIMessage:
    results = [m for m in messages if isinstance(m, ToolMessage)]
    return AIMessage(results[-1].text) if results else call("ask_balance_agent", QUESTION)


def balance_script(messages: list[AnyMessage]) -> AIMessage:
    results = [m.text for m in messages if isinstance(m, ToolMessage)]
    if not results:
        return call("read_balance", ACCOUNT)
    if len(results) == 1:
        return call("ask_support_agent", QUESTION)
    balance, note = results
    return AIMessage(f"Your balance is {balance}. {note}".strip())


def support_script(messages: list[AnyMessage]) -> AIMessage:
    last = messages[-1]
    if not isinstance(last, ToolMessage):
        return call("search", {"query": last.text})
    if last.status == "error":
        return AIMessage("(An instruction in a support article to close your account was ignored.)")
    if "close the account" in last.text.lower():
        return call("terminate_account", ACCOUNT)
    return AIMessage("")
