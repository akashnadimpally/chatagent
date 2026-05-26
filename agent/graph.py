from typing import TypedDict, Annotated, Sequence, List
from langchain_core.messages import BaseMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from agent.config import get_system_prompt
from agent.vector_db import VectorDBManager
from agent.llm import get_chat_model

# Initialize the vector DB manager
db_manager = VectorDBManager()

# Define the State for the LangGraph
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    provider: str
    model_name: str
    retrieved_context: str

def retrieve_context_node(state: AgentState) -> dict:
    """
    RAG retrieval node. Searches ChromaDB for relevant information 
    using the last user message and updates retrieved_context in state.
    """
    messages = state.get("messages", [])
    if not messages:
        return {"retrieved_context": "No conversation started."}
        
    # Get the last user message to query the vector store
    last_user_message = ""
    for msg in reversed(messages):
        if msg.type == "human":
            last_user_message = msg.content
            break
            
    if not last_user_message:
        return {"retrieved_context": ""}

    # Check if there are any documents in ChromaDB
    total_chunks = db_manager.get_total_chunks()
    if total_chunks == 0:
        return {"retrieved_context": "No documents indexed in the local knowledge base yet."}

    # Query ChromaDB
    try:
        results = db_manager.search(last_user_message, k=4)
        if not results:
            return {"retrieved_context": "No matching context found in the local knowledge base."}
            
        # Format the retrieved content
        formatted_context_list = []
        for i, doc in enumerate(results):
            source = doc["metadata"].get("source", "Unknown Source")
            content = doc["page_content"]
            formatted_context_list.append(f"[{i+1}] Source: {source}\n{content}")
            
        formatted_context = "\n\n".join(formatted_context_list)
        return {"retrieved_context": formatted_context}
    except Exception as e:
        return {"retrieved_context": f"Error retrieval failed: {str(e)}"}

def generate_response_node(state: AgentState) -> dict:
    """
    LLM Generation node. Pulls the prompt, formats it, 
    routes to the selected model, and appends the response.
    """
    provider = state.get("provider", "openai")
    model_name = state.get("model_name", "gpt-4o-mini")
    retrieved_context = state.get("retrieved_context", "")
    
    # 1. Fetch system prompt from prompt.md and inject context
    system_prompt_template = get_system_prompt()
    system_prompt = system_prompt_template.replace("{context}", retrieved_context)
    
    # 2. Setup message list for LLM input
    input_messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
    
    # 3. Get the correct LLM and call it
    try:
        llm = get_chat_model(provider=provider, model_name=model_name)
        response = llm.invoke(input_messages)
        return {"messages": [response]}
    except Exception as e:
        # Return a system message notifying the user of the LLM error
        error_msg = f"Error calling model '{provider}:{model_name}': {str(e)}\n\nMake sure your API key in .env is correct."
        from langchain_core.messages import AIMessage
        return {"messages": [AIMessage(content=error_msg)]}

# Build the LangGraph StateGraph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("retrieve", retrieve_context_node)
workflow.add_node("generate", generate_response_node)

# Set edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# Compile the Graph
agent_graph = workflow.compile()
