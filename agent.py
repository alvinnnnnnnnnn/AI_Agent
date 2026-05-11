import os
import json 

from openai import OpenAI
from dotenv import load_dotenv

from tools import TOOL_SCHEMAS, TOOL_FUNCTIONS
from tools import recall_sessions, save_session

load_dotenv()

client = OpenAI(
    base_url = "https://integrate.api.nvidia.com/v1",
    api_key = os.getenv("NVIDIA_API_KEY")
)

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

while True:
    user_input = input("\nAsk a question (or 'quit' to exit): ")
    if user_input.lower() == "quit":
        break
    
    past_research = recall_sessions(user_input)
    skill = load_skill(user_input)
    messages = [
        {
            "role": "system", 
            "content": "You are a research assistant. Use search_notes for database and SQL questions. "
            "Use web_search for current events and general information." + skill + past_research
        },
        {"role": "user", "content": user_input},
    ]

    # ReAct loop
    step = 0
    while True:
        step += 1

        # Max steps safety net
        if step > MAX_STEPS:
            print(f"\n  Hit max steps ({MAX_STEPS}), forcing answer...")
            final = client.chat.completions.create(
                model="meta/llama-3.3-70b-instruct",
                messages=messages,
                stream=False,
            )
            print(f"\n{final.choices[0].message.content}")
            break

        completion = client.chat.completions.create(
            model="meta/llama-3.3-70b-instruct",
            messages=messages,
            tools=TOOL_SCHEMAS,
            stream=False,
        )

        assistant_message = completion.choices[0].message
        messages.append(assistant_message)

        if assistant_message.tool_calls:
            for tool_call in assistant_message.tool_calls:
                args = json.loads(tool_call.function.arguments)
                fn = TOOL_FUNCTIONS[tool_call.function.name]
                result = fn(**args)
                print(f"  [{step}/{MAX_STEPS}] Called: {tool_call.function.name}({args})")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            print(f"\n{assistant_message.content}")

            save = input("\nSave to memory? (y/n): ")
            if save.lower() == "y":
                save_session(user_input, assistant_message.content)
                print("Saved.")
                
            break