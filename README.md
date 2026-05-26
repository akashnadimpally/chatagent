# Local Desktop AI Agent Platform (LangGraph + ChromaDB + Multi-Model Router + MCP)

A complete local desktop AI Agent platform with dynamic model routing (OpenAI, Anthropic, Gemini, Deepseek, Hugging Face) and local Retrieval-Augmented Generation (RAG) using ChromaDB.

---

## Features

1. **Multi-Model Router**: Switch models dynamically at runtime (OpenAI, Anthropic Claude, Google Gemini, Deepseek, and Hugging Face serverless API models).
2. **Local RAG (ChromaDB)**: Uses a local embedding model (`all-MiniLM-L6-v2`) to keep your vector database formatted, free, and local, independent of which LLM provider you choose for chatting.
3. **Editable System Prompts**: Tweak instructions dynamically inside `prompt.md` or directly through the UI.
4. **Standalone MCP Server**: Expose the agent and knowledge base tools to external tools like Claude Desktop or Cursor.
5. **Streamlit Web UI**: Chat interface with visual model selectors, API key diagnostics, a knowledge base dashboard (for uploading PDF/txt/md files), and an active system prompt editor.

---

## Directory Structure

```text
├── .env.example              # Template for API keys
├── prompt.md                 # System instructions (editable markdown)
├── requirements.txt          # Package list
├── Dockerfile                # Containerization setup
├── docker-compose.yml        # Docker composition orchestration
├── app.py                    # Streamlit Dashboard UI
├── mcp_server.py             # Standalone MCP Server
├── agent/
│   ├── config.py             # Configuration / Prompt loading logic
│   ├── llm.py                # LLM client router/initializers
│   ├── vector_db.py          # ChromaDB managers and encoders
│   └── graph.py              # LangGraph compilation
└── chroma_data/              # Local persistent Chroma database directory
```

---

## Local Setup

### 1. Install Dependencies
Ensure you have Python 3.10+ installed.

```bash
# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 2. Configuration
Copy `.env.example` to `.env` and fill in the API keys for the providers you wish to use:

```bash
cp .env.example .env
```

Open `.env` and add your keys (e.g. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, or `HUGGINGFACEHUB_API_TOKEN`).

### 3. Run the Streamlit Chat UI
Run the web interface:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. You can select your provider, chat, upload files (PDFs, text, markdown) to ChromaDB, and view matching sources on every turn!

---

## Local Models with Ollama (Dockerized)

Ollama is now fully integrated into the `docker-compose.yml` stack! You don't need to run a standalone application on your desktop anymore.

### 1. Start the Stack
Bring up the Streamlit agent and the Ollama server together:
```bash
docker-compose up --build -d
```

### 2. Download a Model
Since Ollama is running inside a Docker container, you can pull new models by executing a command directly inside the container. For example, to download `llama3` or `mistral`:
```bash
docker exec -it ollama ollama pull llama3
docker exec -it ollama ollama pull mistral
```

### 3. Dynamically Detect Models
The application dynamically checks if Ollama is running at its Docker networking endpoint (`http://ollama:11434`). The UI dropdown will **automatically list all models** you've pulled into the container!

---

## Azure AI Foundry Integration

You can connect your agent directly to models hosted on Azure AI Foundry. The platform supports both **Azure AI Serverless Inference** endpoints (like Llama/Mistral on Azure) and standard **Azure OpenAI** endpoints (like GPT-4).

### Configuration in `.env`
Update your `.env` file with your Azure credentials and preferred deployment names:

```env
# Your Azure API Key
AZURE_FOUNDRY_API_KEY="your-azure-api-key"

# Your Endpoint URL (e.g. Serverless endpoint or Azure OpenAI endpoint)
AZURE_FOUNDRY_ENDPOINT="https://your-endpoint.models.ai.azure.com/v1"

# Comma-separated list of your deployment/model names to show in the UI dropdown
AZURE_FOUNDRY_MODELS="gpt-4o,Meta-Llama-3-8B-Instruct,my-custom-deployment"

# Optional: Set this ONLY if you are connecting to standard Azure OpenAI (GPT-4)
# AZURE_FOUNDRY_API_VERSION="2024-02-15-preview"
```

Once configured, simply select the **Azure AI Foundry** environment category in the app sidebar to switch to these models!

---

## Azure AI Multimodal Studio

This branch adds advanced multimodal capabilities directly into the desktop agent, allowing you to interact via images, videos, pre-recorded audio, and live voice conversations.

### Supported Features
- **🖼️ Image to Text**: Upload any local image and ask questions, generate detailed summaries, or extract key items using GPT-4o Vision.
- **🎬 Video to Text**: Analyze video events chronologically. OpenCV extracts scenes and timestamps, which are processed by GPT-4o Vision and compiled into a unified narrative.
- **🎤 Speech to Text**: Transcribe audio files (WAV, MP3, FLAC) or recorded snippets into text, with an option to immediately feed them as inputs to the conversational agent.
- **🔴 Live Interactive**: Stream your microphone continuously. When the system detects you have paused speaking for **5 or more seconds**, it will auto-transcribe your speech and send it to the agent, providing a seamless hands-free conversation.

### Configuration in `.env`
To unlock all multimodal features, configure these variables:

```env
# Vision model (must support vision, e.g. gpt-4o)
AZURE_FOUNDRY_VISION_MODEL=gpt-4o

# Dedicated Speech Service resource (Required for audio/live voice)
# Create a 'Speech Service' in the Azure Portal to get these keys.
AZURE_SPEECH_KEY="your-speech-api-key"
AZURE_SPEECH_REGION="eastus"
```

---

## Standalone Model Context Protocol (MCP) Server

Other applications (like Cursor, Claude Desktop, or Windsurf) can connect to this desktop agent to ask questions, index files, or search your personal database.

### Running the MCP Server

Ensure your virtual environment is active, then run:

```bash
python mcp_server.py
```

### Registering with Claude Desktop

To connect your local agent to Claude Desktop, add the server configuration to your `claude_desktop_config.json` (located at `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS):

```json
{
  "mcpServers": {
    "desktop-agent": {
      "command": "/Users/akashnadimpally/Desktop/Alpha/Setup/set1/venv/bin/python",
      "args": [
        "/Users/akashnadimpally/Desktop/Alpha/Setup/set1/mcp_server.py"
      ],
      "env": {
        "OPENAI_API_KEY": "your-key-here",
        "ANTHROPIC_API_KEY": "your-key-here",
        "GEMINI_API_KEY": "your-key-here",
        "DEEPSEEK_API_KEY": "your-key-here",
        "HUGGINGFACEHUB_API_TOKEN": "your-key-here"
      }
    }
  }
}
```

*Note: Replace path variables with absolute paths matching your directory setup.*
Once configured, Claude Desktop will show a hammer icon with access to:
- `ask_agent`: Talks to your agent graph (running RAG & selected models).
- `index_file`: Adds a file on your desktop to ChromaDB.
- `search_knowledge_base`: Retrieves matching context.
- `list_indexed_files`: Lists active documents.
- `clear_knowledge_base`: Wipes the vector database.

---

## Troubleshooting

### Streamlit asking for email on first run
If you see the following prompt when running Streamlit for the first time:
```text
👋 Welcome to Streamlit!
If you'd like to receive helpful onboarding emails...
```
You can simply **press Enter** in the terminal to leave it blank and continue. 
To disable this permanently, you can create a `~/.streamlit/config.toml` file and add:
```toml
[browser]
gatherUsageStats = false
```
