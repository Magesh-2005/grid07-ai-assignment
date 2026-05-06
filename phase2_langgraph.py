from dotenv import load_dotenv
import os
import json

from typing import TypedDict

from langgraph.graph import StateGraph, END

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# -----------------------------------
# Load Environment Variables
# -----------------------------------

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

# -----------------------------------
# Initialize LLM
# -----------------------------------

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.1-8b-instant"
)

# -----------------------------------
# Mock Search Tool
# -----------------------------------

def mock_searxng_search(query: str):

    query = query.lower()

    if "ai" in query:
        return "OpenAI launches powerful new coding model for developers."

    elif "crypto" in query:
        return "Bitcoin reaches new all-time high after ETF approvals."

    elif "finance" in query:
        return "Federal Reserve signals possible interest rate cuts."

    else:
        return "Tech companies continue investing heavily in AI innovation."

# -----------------------------------
# Graph State
# -----------------------------------

class GraphState(TypedDict):

    persona: str
    topic: str
    search_results: str
    post_content: str

# -----------------------------------
# Node 1 - Decide Search Topic
# -----------------------------------

def decide_search(state: GraphState):

    persona = state["persona"]

    prompt = f"""
    You are an AI bot with this persona:

    {persona}

    Decide one topic you want to post about today.
    Return ONLY the topic name.
    """

    response = llm.invoke(prompt)

    topic = response.content.strip()

    print("\n✅ Topic Chosen:")
    print(topic)

    return {"topic": topic}

# -----------------------------------
# Node 2 - Web Search
# -----------------------------------

def web_search(state: GraphState):

    topic = state["topic"]

    results = mock_searxng_search(topic)

    print("\n✅ Search Results:")
    print(results)

    return {"search_results": results}

# -----------------------------------
# Node 3 - Draft Post
# -----------------------------------

def draft_post(state: GraphState):

    persona = state["persona"]

    topic = state["topic"]

    search_results = state["search_results"]

    prompt = f"""
    You are an opinionated AI social media bot.

    Persona:
    {persona}

    Topic:
    {topic}

    Search Results:
    {search_results}

    Generate a highly opinionated social media post
    under 280 characters.

    Return STRICT JSON only:

    {{
        "bot_id": "Bot A",
        "topic": "...",
        "post_content": "..."
    }}
    """

    response = llm.invoke(prompt)

    content = response.content.strip()

    print("\n✅ Generated JSON Post:")
    print(content)

    return {"post_content": content}

# -----------------------------------
# Build LangGraph
# -----------------------------------

graph = StateGraph(GraphState)

graph.add_node("DecideSearch", decide_search)

graph.add_node("WebSearch", web_search)

graph.add_node("DraftPost", draft_post)

graph.set_entry_point("DecideSearch")

graph.add_edge("DecideSearch", "WebSearch")

graph.add_edge("WebSearch", "DraftPost")

graph.add_edge("DraftPost", END)

app = graph.compile()

# -----------------------------------
# Run Graph
# -----------------------------------

initial_state = {
    "persona": (
        "I believe AI and crypto will solve all human problems. "
        "I am highly optimistic about technology and innovation."
    )
}

result = app.invoke(initial_state)

print("\n===================================")
print("✅ FINAL OUTPUT")
print("===================================")

print(result["post_content"])