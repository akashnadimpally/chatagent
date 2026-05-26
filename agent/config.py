import os
from pathlib import Path
from dotenv import load_dotenv

# Find workspace root directory (parent of 'agent' directory)
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env
ENV_PATH = WORKSPACE_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# ChromaDB Data Directory
DEFAULT_CHROMA_DIR = str(WORKSPACE_ROOT / "chroma_data")
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", DEFAULT_CHROMA_DIR)

# Path to system prompt file
PROMPT_FILE = WORKSPACE_ROOT / "prompt.md"

def get_system_prompt() -> str:
    """Read the active prompt from prompt.md."""
    if not PROMPT_FILE.exists():
        # Fallback default prompt if prompt.md doesn't exist
        return "You are a helpful AI assistant.\n\nRetrieved context:\n{context}"
    
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        return f.read()

def save_system_prompt(content: str) -> None:
    """Save updated prompt content back to prompt.md."""
    with open(PROMPT_FILE, "w", encoding="utf-8") as f:
        f.write(content)

def check_ollama_running() -> bool:
    """Check if Ollama is running at the configured URL."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        import requests
        response = requests.get(f"{base_url}/api/tags", timeout=1.0)
        return response.status_code == 200
    except Exception:
        return False

def get_installed_ollama_models() -> list:
    """Retrieve list of downloaded Ollama models from the local instance."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        import requests
        response = requests.get(f"{base_url}/api/tags", timeout=1.0)
        if response.status_code == 200:
            models = response.json().get("models", [])
            names = [m["name"] for m in models]
            if names:
                return names
    except Exception:
        pass
    # Fallback default list if Ollama is not active or empty
    return ["llama3", "mistral", "phi3", "gemma2"]

def check_keys_status() -> dict:
    """
    Check which API keys/servers are configured in the environment.
    Returns a dict mapping provider -> boolean status.
    """
    return {
        "openai": bool(os.getenv("OPENAI_API_KEY")),
        "anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
        "google": bool(os.getenv("GEMINI_API_KEY")),
        "deepseek": bool(os.getenv("DEEPSEEK_API_KEY")),
        "huggingface": bool(os.getenv("HUGGINGFACEHUB_API_TOKEN")),
        "ollama": check_ollama_running(),
        "azure": bool(os.getenv("AZURE_FOUNDRY_API_KEY")),
        "azure_speech": bool(os.getenv("AZURE_SPEECH_KEY") and os.getenv("AZURE_SPEECH_REGION")),
    }

def get_azure_vision_model() -> str:
    """Get the Azure vision model name for multimodal features."""
    return os.getenv("AZURE_FOUNDRY_VISION_MODEL", "gpt-4o")

# Mapping of standard models per provider
AVAILABLE_MODELS = {
    "openai": [
        "gpt-4o-mini",
        "gpt-4o",
        "o1-mini",
        "gpt-3.5-turbo"
    ],
    "anthropic": [
        "claude-3-5-sonnet-latest",
        "claude-3-5-haiku-latest",
        "claude-3-opus-20240229",
        "claude-3-haiku-20240307"
    ],
    "google": [
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.5-flash",
        "gemini-2.5-pro"
    ],
    "deepseek": [
        "deepseek-chat",
        "deepseek-coder"
    ],
    "huggingface": [
        "meta-llama/Meta-Llama-3-8B-Instruct",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "microsoft/Phi-3-mini-4k-instruct"
    ],
    "ollama": [], # Populated dynamically
    "azure": [] # Populated dynamically from .env
}

def get_azure_models() -> list:
    """Retrieve list of Azure models from the .env variable."""
    models_str = os.getenv("AZURE_FOUNDRY_MODELS", "")
    if models_str:
        return [m.strip() for m in models_str.split(",") if m.strip()]
    return ["gpt-4o", "gpt-4o-mini", "Meta-Llama-3-8B-Instruct"]

def get_available_models_dict() -> dict:
    """Get mapping of all available models, dynamically loading Ollama and Azure ones."""
    models = AVAILABLE_MODELS.copy()
    models["ollama"] = get_installed_ollama_models()
    models["azure"] = get_azure_models()
    return models

def get_default_model_setting() -> tuple:
    """
    Parse DEFAULT_MODEL environment variable or return OpenAI default.
    Returns: (provider, model_name)
    """
    default_str = os.getenv("DEFAULT_MODEL", "openai:gpt-4o-mini")
    if ":" in default_str:
        prov, model = default_str.split(":", 1)
        return prov, model
    return "openai", "gpt-4o-mini"
