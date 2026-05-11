import os
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool as lc_tool
from langgraph.graph import StateGraph, END

from tools import web_search as _web_search, search_notes as _search_notes
from tools import recall_sessions, save_session

load_dotenv()

MAX_STEPS = 5

llm = ChatOpenAI(
    model="meta/llama-3.3-70b-instruct",
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1",
    temperature=0.2,
)

@lc_tool
def web_search(query: str) -> str:
    """Search the web for current information. Use this when you
    need up-to-date facts, recent news, or anything not in your
    training data.
    """
    return _web_search(query)

@lc_tool
def search_notes(query: str) -> str:
    """Search your personal course notes for information about databases,
    SQL, normalization, triggers, ER models, and relational algebra.
    Use this when the question is about database concepts or SQL.
    """
    return _search_notes(query)

tools = [web_search, search_notes]
llm_with_tools = llm.bind_tools(tools)

class ResearchState(TypedDict):
    query: str
    findings: list[str]
    sources: list[str]
    search_count: int
    is_sufficient: bool
    final_answer: str
    system_prompt: str


def load_skill(user_input: str) -> str:
    lower = user_input.lower()
    if any(word in lower for word in ["sql", "database", "table", "query", "trigger", "normali", "foreign key", "primary key", "bcnf"]):
        path = "skills/database_expert.md"
    else:
        return ""
    try:
        with open(path) as f:
            return "\n\n" + f.read()
    except FileNotFoundError:
        return ""

def plan_node(state: ResearchState) -> dict:
    """Plan and execute a search step.

    bind_tools gives the model the ability to call tools.
    LangChain handles the tool schema generation automatically
    from the @lc_tool docstrings — no hand-written JSON needed.
    """
    print(f"\n  [Plan] Thinking about what to search...")

    findings_so_far = ""
    if state["findings"]:
        findings_so_far = "\n\nWhat I've found so far:\n" + "\n".join(
            f"- {f[:150]}..." for f in state["findings"]
        )

    plan_prompt = (
        f"Research question: {state['query']}\n"
        f"Searches done: {state['search_count']}/{MAX_STEPS}\n"
        f"{findings_so_far}\n\n"
        f"What do I still need to find out? Call the appropriate tool."
    )

    # bind_tools means the model can choose to call web_search or search_notes
    response = llm_with_tools.invoke([
        SystemMessage(content=state["system_prompt"]),
        HumanMessage(content=plan_prompt),
    ])

    # Process tool calls if any
    tool_results = []
    tool_sources = []
    tool_map = {t.name: t for t in tools}

    if response.tool_calls:
        for tc in response.tool_calls:
            tool_fn = tool_map[tc["name"]]
            result = tool_fn.invoke(tc["args"])
            print(f"  [Plan] Called: {tc['name']}({tc['args']})")
            tool_results.append(f"[{tc['name']}] {result[:500]}")

            for line in str(result).split("\n"):
                if line.startswith("URL:"):
                    tool_sources.append(line.replace("URL: ", ""))

    return {
        "findings": state["findings"] + tool_results,
        "sources": state["sources"] + tool_sources,
        "search_count": state["search_count"] + 1,
    }


def evaluate_node(state: ResearchState) -> dict:
    """Evaluate whether we have enough information."""
    print(f"  [Evaluate] Checking sufficiency...")

    eval_prompt = (
        f"Research question: {state['query']}\n\n"
        f"Findings ({len(state['findings'])} items):\n"
        + "\n".join(f"- {f[:200]}" for f in state["findings"])
        + f"\n\nSearches used: {state['search_count']}/{MAX_STEPS}\n\n"
        f"Do you have enough information for a comprehensive answer?\n"
        f'Respond with ONLY JSON: {{"sufficient": true/false, "reason": "why"}}'
    )

    # Plain llm (no tools) — this node only evaluates, never searches
    response = llm.invoke([
        SystemMessage(content="You evaluate research completeness. Respond only with JSON."),
        HumanMessage(content=eval_prompt),
    ])

    try:
        text = response.content.strip()
        if "```" in text:
            text = text.split("```")[1].replace("json", "").strip()
        evaluation = __import__("json").loads(text)
        is_sufficient = evaluation.get("sufficient", False)
        reason = evaluation.get("reason", "")
    except Exception:
        is_sufficient = state["search_count"] >= MAX_STEPS
        reason = "Parse failed, defaulting on search count."

    if state["search_count"] >= MAX_STEPS:
        is_sufficient = True
        reason = "Hit max steps."

    status = "Sufficient" if is_sufficient else "Need more"
    print(f"  [Evaluate] {status}: {reason}")

    return {"is_sufficient": is_sufficient}


def synthesize_node(state: ResearchState) -> dict:
    """Write the final answer from all findings."""
    print(f"  [Synthesize] Writing final answer...")

    synth_prompt = (
        f"Research question: {state['query']}\n\n"
        f"All findings:\n" + "\n\n".join(state["findings"])
        + f"\n\nSources: {', '.join(state['sources'][:10]) if state['sources'] else 'None'}\n\n"
        f"Write a comprehensive answer. Cite sources where possible."
    )

    # Plain llm (no tools) — just generate text
    response = llm.invoke([
        SystemMessage(content=state["system_prompt"]),
        HumanMessage(content=synth_prompt),
    ])

    return {"final_answer": response.content}


def should_continue(state: ResearchState) -> str:
    if state["is_sufficient"]:
        return "synthesize"
    return "plan"

def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("plan", plan_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge("plan", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        should_continue,
        {"plan": "plan", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    graph.set_entry_point("plan")
    return graph.compile()

agent = build_graph()

while True:
    user_input = input("\nAsk a question (or 'quit' to exit): ")
    if user_input.lower() == "quit":
        break

    skill = load_skill(user_input)
    past_research = recall_sessions(user_input)
    system_prompt = (
        "You are a research assistant. Use search_notes for database and SQL questions. "
        "Use web_search for current events and general information."
        + skill + past_research
    )

    final_state = agent.invoke({
        "query": user_input,
        "findings": [],
        "sources": [],
        "search_count": 0,
        "is_sufficient": False,
        "final_answer": "",
        "system_prompt": system_prompt,
    })

    print(f"\n{final_state['final_answer']}")

    save = input("\nSave to memory? (y/n): ")
    if save.lower() == "y":
        save_session(user_input, final_state["final_answer"])
        print("Saved.")