import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool as lc_tool
from tools import web_search as _web_search, search_notes as _search_notes
from tools import recall_sessions, save_session

load_dotenv()

MAX_STEPS = 5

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

llm = ChatOpenAI(
    model="meta/llama-3.3-70b-instruct",
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1",
    temperature=0.2,
)

while True:
    user_input = input("\nAsk a question (or 'quit' to exit): ")
    if user_input.lower() == "quit":
        break

    # Load skill and episodic memory
    skill = load_skill(user_input)
    past_research = recall_sessions(user_input)
    
    system_prompt = (
        "You are a research assistant. Use search_notes for database and SQL questions. "
        "Use web_search for current events and general information."
        + skill + past_research
    )

    # Rebuild agent each question so the system prompt includes the right skill and memory
    agent = create_react_agent(
        model=llm,
        tools=[web_search, search_notes],
        prompt=system_prompt,
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        {"recursion_limit": MAX_STEPS * 2},  # max steps for the ReAct loop
    )

    answer = result["messages"][-1].content
    print(f"\n{answer}")

    save = input("\nSave to memory? (y/n): ")
    if save.lower() == "y":
        save_session(user_input, answer)
        print("Saved.")