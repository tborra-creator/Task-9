import os
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# ----------------------------
# API KEY (must be set in terminal)
# export OPENAI_API_KEY="..."
# ----------------------------

llm = ChatOpenAI(model="gpt-3.5-turbo")

# ----------------------------
# KNOWLEDGE BASE
# ----------------------------

facts = [
    ("father", "abraham", "homer"),
    ("father", "homer", "bart"),
    ("mother", "marge", "bart"),
    ("mother", "marge", "lisa"),
    ("father", "homer", "lisa"),
]

# ----------------------------
# SIMPLE RAG RETRIEVAL
# ----------------------------

def retrieve(state):
    query = state["query"].lower()
    relevant = []

    for f in facts:
        if any(word in f for word in query.split()):
            relevant.append(f)

    if not relevant:
        relevant = facts[:3]

    state["facts"] = relevant
    return state

# ----------------------------
# RELEVANCE CHECK NODE
# ----------------------------

def relevance_node(state):
    state["relevant"] = len(state["facts"]) > 0
    return state

# ----------------------------
# LOGIC ENGINE
# ----------------------------

def infer(state):
    trace = []

    for rel, a, b in state["facts"]:
        trace.append(f"{rel}({a},{b})")

    if ("father", "abraham", "homer") in state["facts"] and \
       ("father", "homer", "bart") in state["facts"]:
        state["result"] = True
        trace.append("grandparent(abraham,bart)=True")
    else:
        state["result"] = False
        trace.append("grandparent(abraham,bart)=False")

    state["trace"] = trace
    return state

# ----------------------------
# BUILD LANGGRAPH
# ----------------------------

workflow = StateGraph(dict)

workflow.add_node("retrieve", retrieve)
workflow.add_node("relevance", relevance_node)
workflow.add_node("infer", infer)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "relevance")
workflow.add_edge("relevance", "infer")
workflow.add_edge("infer", END)

app = workflow.compile()

# ----------------------------
# RUN
# ----------------------------

query = {"query": "Is Abraham Bart grandparent?"}

result = app.invoke(query)

print("\nRESULT:")
print(result["result"])

print("\nRELEVANCE:")
print(result["relevant"])

print("\nTRACE:")
for t in result["trace"]:
    print("-", t)