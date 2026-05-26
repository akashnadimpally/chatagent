import os
import sys
from typing import List, Dict, Any
from mcp.server.fastmcp import FastMCP

# Ensure the workspace directory is in the python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agent.config import get_default_model_setting, check_keys_status
from agent.vector_db import VectorDBManager
from agent.graph import agent_graph
from langchain_core.messages import HumanMessage, AIMessage

# Initialize FastMCP Server
mcp = FastMCP("DesktopAgentServer")

# Initialize DB Manager
try:
    db_manager = VectorDBManager()
except Exception as e:
    # Print to stderr to avoid corrupting stdio transport protocol
    print(f"Error initializing VectorDB: {e}", file=sys.stderr)
    db_manager = None

@mcp.tool()
def ask_agent(query: str, provider: str = None, model: str = None) -> str:
    """
    Query the conversational desktop agent with custom instructions and local RAG context.
    
    Args:
        query: The user query or question.
        provider: Optional. LLM provider (openai, anthropic, google, deepseek, huggingface, ollama).
        model: Optional. Specific model ID (e.g. gpt-4o-mini, claude-3-5-sonnet-latest, or local Ollama names like llama3).
    """
    # 1. Resolve provider and model defaults if not provided
    default_prov, default_mod = get_default_model_setting()
    active_provider = provider if provider else default_prov
    active_model = model if model else default_mod
    
    # 2. Check if keys exist
    keys_status = check_keys_status()
    if not keys_status.get(active_provider):
        return (
            f"Error: API key for provider '{active_provider}' is not set in the desktop agent's environment.\n"
            f"Please check your .env file or supply it in the agent dashboard."
        )

    # 3. Create state and invoke LangGraph
    state = {
        "messages": [HumanMessage(content=query)],
        "provider": active_provider,
        "model_name": active_model,
        "retrieved_context": ""
    }
    
    try:
        output = agent_graph.invoke(state)
        # Find the generated AI response
        ai_messages = [msg for msg in output["messages"] if isinstance(msg, AIMessage)]
        if ai_messages:
            return ai_messages[-1].content
        else:
            return "Error: No AI response was generated."
    except Exception as e:
        return f"Error executing query: {str(e)}"

@mcp.tool()
def index_file(file_path: str) -> str:
    """
    Read, chunk, and index a file on the local desktop into ChromaDB.
    Supports txt, md, and pdf files.
    
    Args:
        file_path: Absolute path to the file.
    """
    if db_manager is None:
        return "Error: ChromaDB vector store is not initialized."
    
    try:
        res = db_manager.add_file(file_path)
        return res
    except Exception as e:
        return f"Error indexing file: {str(e)}"

@mcp.tool()
def search_knowledge_base(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """
    Perform a similarity query directly on the local ChromaDB database.
    Returns matched chunks and their source file information.
    
    Args:
        query: Search string.
        k: Number of relevant results to return.
    """
    if db_manager is None:
        return []
    
    try:
        results = db_manager.search(query, k=k)
        return results
    except Exception as e:
        # Print to stderr for protocol integrity
        print(f"Search failed: {e}", file=sys.stderr)
        return []

@mcp.tool()
def list_indexed_files() -> List[str]:
    """
    List all unique files currently indexed in the local vector store.
    """
    if db_manager is None:
        return []
    
    try:
        return db_manager.get_indexed_documents()
    except Exception as e:
        print(f"Listing failed: {e}", file=sys.stderr)
        return []

@mcp.tool()
def clear_knowledge_base() -> str:
    """
    Clear all records and document embeddings from the local vector database.
    """
    if db_manager is None:
        return "Error: ChromaDB is not initialized."
    
    try:
        db_manager.clear_database()
        return "Successfully cleared all knowledge base documents."
    except Exception as e:
        return f"Error clearing database: {str(e)}"

if __name__ == "__main__":
    # Standard stdio transport
    mcp.run(transport="stdio")
