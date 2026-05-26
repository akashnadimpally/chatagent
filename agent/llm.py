import os
from langchain_core.language_models.chat_models import BaseChatModel

# Importing langchain model wrappers
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

def get_chat_model(provider: str, model_name: str, temperature: float = 0.7) -> BaseChatModel:
    """
    Factory function to get the appropriate LangChain Chat Model wrapper.
    
    Args:
        provider: The LLM provider (openai, anthropic, google, deepseek, huggingface, ollama)
        model_name: The specific model ID (e.g. gpt-4o-mini, claude-3-5-sonnet-latest, etc.)
        temperature: Sampling temperature for the model
        
    Returns:
        An instance of BaseChatModel
    """
    provider = provider.lower()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in the environment or .env file.")
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key
        )

    elif provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set in the environment or .env file.")
        return ChatAnthropic(
            model=model_name,
            temperature=temperature,
            api_key=api_key
        )

    elif provider == "google":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in the environment or .env file.")
        return ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=api_key
        )

    elif provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set in the environment or .env file.")
        # Deepseek is fully OpenAI-API compatible.
        # We specify Deepseek base URL and deepseek-chat model name.
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            temperature=temperature
        )

    elif provider == "huggingface":
        hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not hf_token:
            raise ValueError("HUGGINGFACEHUB_API_TOKEN is not set in the environment or .env file.")
        
        # Hugging Face endpoint via the Serverless Inference API
        llm = HuggingFaceEndpoint(
            repo_id=model_name,
            task="text-generation",
            max_new_tokens=1024,
            temperature=temperature,
            huggingfacehub_api_token=hf_token
        )
        
        # Wrap it with ChatHuggingFace for standard ChatMessage inputs/outputs
        return ChatHuggingFace(llm=llm)

    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        # lazy import to avoid loading issues when Ollama package is not needed
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=temperature
        )

    elif provider == "azure":
        api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
        endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT")
        if not api_key or not endpoint:
            raise ValueError("AZURE_FOUNDRY_API_KEY and AZURE_FOUNDRY_ENDPOINT must be set in .env")
            
        api_version = os.getenv("AZURE_FOUNDRY_API_VERSION")
        
        # If API version is provided, we assume it's a standard Azure OpenAI resource
        if api_version:
            from langchain_openai import AzureChatOpenAI
            return AzureChatOpenAI(
                azure_endpoint=endpoint,
                api_version=api_version,
                api_key=api_key,
                azure_deployment=model_name,
                temperature=temperature
            )
        else:
            # Otherwise, use standard OpenAI client for Azure AI Foundry Serverless Inference endpoints
            return ChatOpenAI(
                api_key=api_key,
                base_url=endpoint,
                model=model_name,
                temperature=temperature
            )

    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Supported: openai, anthropic, google, deepseek, huggingface, ollama, azure")
