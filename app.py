import os
import tempfile
import streamlit as st
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage

# Import agent configurations and modules
from agent.config import (
    get_system_prompt,
    save_system_prompt,
    check_keys_status,
    AVAILABLE_MODELS,
    get_available_models_dict,
    get_default_model_setting
)
from agent.vector_db import VectorDBManager
from agent.graph import agent_graph
from agent import multimodal


# Setup page layout
st.set_page_config(
    page_title="Antigravity Desktop Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    
    .status-dot {
        height: 10px;
        width: 10px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 8px;
    }
    .status-active { background-color: #22c55e; }
    .status-inactive { background-color: #ef4444; }
    
    .file-card {
        padding: 10px;
        border-radius: 8px;
        border: 1px solid #e5e7eb;
        background-color: #f9fafb;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
    
    /* Dark mode adjustments for cards if theme is dark */
    @media (prefers-color-scheme: dark) {
        .file-card {
            border-color: #374151;
            background-color: #1f2937;
        }
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session States
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Initialize VectorDB
try:
    db_manager = VectorDBManager()
except Exception as e:
    st.error(f"Failed to initialize ChromaDB / Embeddings: {e}")
    db_manager = None

# Sidebar Controls
st.sidebar.markdown("<h2 style='font-family: Outfit; font-weight: 600;'>Settings</h2>", unsafe_allow_html=True)

# 1. Select Provider and Model (Moved to the very top for clear initial choice)
st.sidebar.markdown("### Choice of Core Engine")
default_prov, default_mod = get_default_model_setting()

# Load available models dictionary dynamically
models_dict = get_available_models_dict()

# Group Providers into Environments
environment_options = [
    "Local (Ollama / Hugging Face)", 
    "Azure AI Foundry", 
    "Other Cloud Providers"
]

# Determine default environment based on default_prov
if default_prov in ["huggingface", "ollama"]:
    default_env_idx = 0
elif default_prov == "azure":
    default_env_idx = 1
else:
    default_env_idx = 2

selected_environment = st.sidebar.radio(
    "Choose Environment", 
    options=environment_options, 
    index=default_env_idx,
    help="Select 'Local' to use completely private offline models via Ollama or Hugging Face. Select 'Azure' to connect to your Azure AI Foundry resource."
)

if selected_environment == "Local (Ollama / Hugging Face)":
    env_providers = ["ollama", "huggingface"]
elif selected_environment == "Azure AI Foundry":
    env_providers = ["azure"]
else:
    env_providers = ["openai", "anthropic", "google", "deepseek"]

api_status = check_keys_status()

# Allow selection of inactive providers too (with warning)
selected_provider = st.sidebar.selectbox(
    "Select Provider",
    options=env_providers,
    index=env_providers.index(default_prov) if default_prov in env_providers else 0,
    format_func=lambda x: f"{x.capitalize()} (Active)" if api_status.get(x) else f"{x.capitalize()} (No Key/Server)"
)

# Show warning if selected provider doesn't have an active API key / running status
if not api_status.get(selected_provider):
    if selected_provider == "ollama":
        st.sidebar.warning("Warning: Ollama server is not detected. Make sure it is running or check the base URL.")
    else:
        st.sidebar.warning(f"Warning: {selected_provider.capitalize()} API key or endpoint is not set. Add it in the expansion panel or the `.env` file.")

selected_model = st.sidebar.selectbox(
    "Select Model",
    options=models_dict.get(selected_provider, []),
    index=0
)

# Chat parameters
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.1)

st.sidebar.divider()

# 2. API Key Diagnostic Status
st.sidebar.markdown("### API Provider Status")

# Make sure env changes propagate (optional manual override)
for provider, active in api_status.items():
    dot_class = "status-active" if active else "status-inactive"
    label = "Configured" if active else "Missing Key"
    # Customize label for Ollama
    if provider == "ollama":
        label = "Running" if active else "Not Detected"
    st.sidebar.markdown(
        f"<div style='display: flex; align-items: center; margin-bottom: 6px;'>"
        f"<span class='status-dot {dot_class}'></span>"
        f"<b>{provider.capitalize()}</b>: <span style='font-size:0.85rem; color:#888;'>&nbsp;{label}</span>"
        f"</div>",
        unsafe_allow_html=True
    )

# Override inputs in UI in case users want to set them immediately
with st.sidebar.expander("🔑 Add / Override API Keys"):
    openai_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    anthropic_key = st.text_input("Anthropic API Key", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))
    gemini_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", ""))
    deepseek_key = st.text_input("Deepseek API Key", type="password", value=os.getenv("DEEPSEEK_API_KEY", ""))
    hf_token = st.text_input("Hugging Face API Token", type="password", value=os.getenv("HUGGINGFACEHUB_API_TOKEN", ""))
    ollama_url = st.text_input("Ollama Base URL", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    azure_api_key = st.text_input("Azure Foundry API Key", type="password", value=os.getenv("AZURE_FOUNDRY_API_KEY", ""))
    azure_endpoint = st.text_input("Azure Foundry Endpoint", value=os.getenv("AZURE_FOUNDRY_ENDPOINT", ""))
    azure_models = st.text_input("Azure Models (comma-separated)", value=os.getenv("AZURE_FOUNDRY_MODELS", ""))
    azure_speech_key = st.text_input("Azure Speech Key", type="password", value=os.getenv("AZURE_SPEECH_KEY", ""))
    azure_speech_region = st.text_input("Azure Speech Region", value=os.getenv("AZURE_SPEECH_REGION", ""))
    
    if st.button("Apply Keys"):
        if openai_key: os.environ["OPENAI_API_KEY"] = openai_key
        if anthropic_key: os.environ["ANTHROPIC_API_KEY"] = anthropic_key
        if gemini_key: os.environ["GEMINI_API_KEY"] = gemini_key
        if deepseek_key: os.environ["DEEPSEEK_API_KEY"] = deepseek_key
        if hf_token: os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
        if ollama_url: os.environ["OLLAMA_BASE_URL"] = ollama_url
        if azure_api_key: os.environ["AZURE_FOUNDRY_API_KEY"] = azure_api_key
        if azure_endpoint: os.environ["AZURE_FOUNDRY_ENDPOINT"] = azure_endpoint
        if azure_models: os.environ["AZURE_FOUNDRY_MODELS"] = azure_models
        if azure_speech_key: os.environ["AZURE_SPEECH_KEY"] = azure_speech_key
        if azure_speech_region: os.environ["AZURE_SPEECH_REGION"] = azure_speech_region
        st.success("Configuration updated in active memory!")
        st.rerun()

st.sidebar.divider()

# 3. Knowledge Base Status summary
if db_manager:
    st.sidebar.markdown("### Knowledge Base Status")
    chunks_count = db_manager.get_total_chunks()
    doc_count = len(db_manager.get_indexed_documents())
    st.sidebar.metric("Indexed Documents", doc_count)
    st.sidebar.metric("Total Text Chunks", chunks_count)

# Main Application Layout: Four tabs (Chat, Knowledge Base, Prompts, Multimodal)
tab_chat, tab_kb, tab_prompt, tab_multimodal = st.tabs([
    "💬 Conversational Agent", 
    "🗂️ Knowledge Base Manager", 
    "📝 System Prompt Editor",
    "🎙️ Multimodal Studio"
])

# ==================== TAB 1: CHAT INTERFACE ====================
with tab_chat:
    st.markdown("<h1 class='main-title'>Antigravity Desktop Agent</h1>", unsafe_allow_html=True)
    st.markdown("<p class='subtitle'>A local RAG-powered agent with seamless model switching and persistent document memory.</p>", unsafe_allow_html=True)

    # Clear chat button
    col_info, col_clear = st.columns([6, 1])
    with col_clear:
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
            
    with col_info:
        st.info(f"Running Turn: **{selected_provider.capitalize()} ({selected_model})**", icon="🤖")

    # Render conversational log
    for message in st.session_state.chat_history:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        avatar = "👤" if role == "user" else "🤖"
        with st.chat_message(role, avatar=avatar):
            st.markdown(message.content)

    # Chat input
    user_input = st.chat_input("Ask the agent a question...")
    
    if user_input:
        # Render human query immediately
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)
        
        # Append human message to session log
        human_msg = HumanMessage(content=user_input)
        st.session_state.chat_history.append(human_msg)
        
        # Prepare graph state inputs
        # We pass the full history (LangGraph will append or handle state correctly)
        # Note: state["messages"] uses add_messages annotation which will merge correctly
        inputs = {
            "messages": st.session_state.chat_history,
            "provider": selected_provider,
            "model_name": selected_model,
            "retrieved_context": ""
        }
        
        # Run graph
        with st.spinner("Agent is thinking and searching knowledge base..."):
            try:
                output = agent_graph.invoke(inputs)
                
                # Retrieve the last AI message
                ai_messages = [msg for msg in output["messages"] if isinstance(msg, AIMessage)]
                if ai_messages:
                    last_ai_msg = ai_messages[-1]
                    
                    # Output response
                    with st.chat_message("assistant", avatar="🤖"):
                        st.markdown(last_ai_msg.content)
                        
                        # Expose expandable matching sources if RAG actually retrieved content
                        ctx = output.get("retrieved_context", "")
                        if ctx and "No documents indexed" not in ctx and "No conversation started" not in ctx:
                            with st.expander("📂 Inspected Knowledge Base Context"):
                                st.markdown(ctx)
                                
                    # Store in chat history
                    st.session_state.chat_history.append(last_ai_msg)
                else:
                    st.error("No response generated by the agent.")
            except Exception as ex:
                st.error(f"An unexpected error occurred during execution: {ex}")

# ==================== TAB 2: KNOWLEDGE BASE MANAGER ====================
with tab_kb:
    st.markdown("## Personal Knowledge Base (ChromaDB)")
    st.markdown("Upload files (PDF, TXT, MD) to segment and index them into your local vector database.")
    
    col_upload, col_list = st.columns([1, 1])
    
    with col_upload:
        st.markdown("### Ingest Document")
        uploaded_file = st.file_uploader(
            "Select text, markdown or PDF file",
            type=["txt", "md", "pdf"],
            help="The document will be chunked into 1000 character segments with overlap and stored locally."
        )
        
        if uploaded_file is not None:
            if st.button("Index Document", type="primary"):
                # Write file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                try:
                    with st.spinner(f"Processing and indexing {uploaded_file.name}..."):
                        # Re-instantiate DB just in case path was changed
                        db_manager = VectorDBManager()
                        # Index the document
                        result = db_manager.add_file(tmp_path)
                        # Overwrite temp path metadata back to the real name
                        # (add_file uses the path basename for metadata source)
                        # To keep it pretty, let's copy the file with its original name in the temp dir
                        real_tmp_dir = Path(tempfile.gettempdir()) / uploaded_file.name
                        with open(real_tmp_dir, "wb") as f:
                            f.write(uploaded_file.getvalue())
                        
                        result = db_manager.add_file(str(real_tmp_dir))
                        
                        # Clean up temp file
                        if real_tmp_dir.exists():
                            os.remove(real_tmp_dir)
                            
                        st.success(result)
                        st.rerun()
                except Exception as db_err:
                    st.error(f"Failed to index: {db_err}")
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
        
        st.divider()
        st.markdown("### Insert Text Snippet")
        snippet_title = st.text_input("Snippet Title (e.g. Code Snippet, Phone Number)")
        snippet_content = st.text_area("Snippet Text Content", height=150)
        if st.button("Index Snippet"):
            if snippet_title and snippet_content:
                try:
                    db_manager = VectorDBManager()
                    res = db_manager.add_text_snippet(snippet_title, snippet_content)
                    st.success(res)
                    st.rerun()
                except Exception as snip_err:
                    st.error(f"Failed to add snippet: {snip_err}")
            else:
                st.warning("Please fill in both title and text content.")

    with col_list:
        st.markdown("### Indexed Files")
        if db_manager:
            indexed_docs = db_manager.get_indexed_documents()
            if indexed_docs:
                for idx, doc in enumerate(indexed_docs):
                    st.markdown(f"<div class='file-card'>📄 &nbsp; <b>{doc}</b></div>", unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Clear Vector Store Collection", type="secondary"):
                    db_manager.clear_database()
                    st.success("All indexed documents cleared!")
                    st.rerun()
            else:
                st.info("No documents indexed in your local database yet. Upload a file on the left to start.")
        else:
            st.error("ChromaDB connection unavailable.")

# ==================== TAB 3: SYSTEM PROMPT EDITOR ====================
with tab_prompt:
    st.markdown("## System Instructions Configuration")
    st.markdown("The agent loads its core prompt dynamically from [prompt.md](file:///Users/akashnadimpally/Desktop/Alpha/Setup/set1/prompt.md). You can edit the prompt style and directives below and click save to overwrite the active config file.")
    
    current_prompt = get_system_prompt()
    edited_prompt = st.text_area("Edit prompt.md content:", value=current_prompt, height=450)
    
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Save Changes", type="primary"):
            # Ensure the `{context}` placeholder exists
            if "{context}" not in edited_prompt:
                st.warning("Warning: Your prompt doesn't include the `{context}` placeholder. Without it, RAG context won't be injected.")
            
            save_system_prompt(edited_prompt)
            st.success("System prompt saved successfully to prompt.md!")
            st.rerun()
    with col2:
        if st.button("Reset to Default"):
            default_prompt = (
                "# System Prompt\n\n"
                "You are Antigravity-Local, a helpful and powerful local desktop AI assistant.\n"
                "Your goal is to answer user queries with precision, using the retrieved context from their personal knowledge base when available.\n\n"
                "---\n\n"
                "## Instructions\n\n"
                "1. **Leverage Knowledge Base**: If relevant context is retrieved, ground your responses in that context. Prioritize facts from the context over general training data.\n"
                "2. **Context Missing**: If the context doesn't contain information to answer the question, and the question specifically refers to \"my documents\" or \"my knowledge base\", politely state that the information is not in the uploaded documents, but offer general assistance.\n"
                "3. **Be Concise and Professional**: Keep answers well-formatted, using markdown, tables, bullet points, and code blocks where appropriate.\n"
                "4. **Current Status**: Always acknowledge which model you are running on when asked (e.g. OpenAI GPT-4o, Claude 3.5 Sonnet, Gemini 1.5, Deepseek, or Hugging Face).\n\n"
                "---\n\n"
                "## Retrieved Context\n\n"
                "The following snippets are relevant search results retrieved from the user's local ChromaDB knowledge base:\n\n"
                "```text\n"
                "{context}\n"
                "```\n"
            )
            save_system_prompt(default_prompt)
            st.success("Prompt reset to default values.")
            st.rerun()

# ==================== TAB 4: MULTIMODAL STUDIO ====================
with tab_multimodal:
    st.markdown("## Multimodal Studio (Azure AI Services)")
    st.markdown("Leverage Azure AI Foundry vision and speech models directly for multi-format analytics.")
    
    sub_tab_img, sub_tab_video, sub_tab_speech, sub_tab_live = st.tabs([
        "🖼️ Image to Text",
        "🎬 Video to Text",
        "🎤 Speech to Text",
        "🔴 Live Interactive"
    ])
    
    # -----------------------------------------------------------------------
    # Image-to-Text
    # -----------------------------------------------------------------------
    with sub_tab_img:
        st.markdown("### Image Analysis")
        uploaded_image = st.file_uploader(
            "Upload an image (JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="img_uploader"
        )
        
        col_img_left, col_img_right = st.columns([1, 1])
        
        with col_img_left:
            image_prompt = st.text_area(
                "Vision Prompt",
                value="Describe this image in detail.",
                height=100,
                key="img_prompt"
            )
            
            analyze_img_btn = st.button("Analyze Image", type="primary", key="img_btn")
            
        with col_img_right:
            if uploaded_image:
                st.image(uploaded_image, caption="Uploaded Image", use_column_width=True)
        
        if uploaded_image and analyze_img_btn:
            with st.spinner("Azure GPT-4o Vision is analyzing image..."):
                try:
                    img_bytes = uploaded_image.getvalue()
                    mime_type = uploaded_image.type
                    description = multimodal.analyze_image(
                        image_bytes=img_bytes,
                        prompt=image_prompt,
                        mime_type=mime_type
                    )
                    st.success("Analysis Complete!")
                    st.markdown("### Agent Description:")
                    st.write(description)
                    
                    # Option to push to chat
                    if st.button("Send Description to Chat"):
                        from langchain_core.messages import HumanMessage, AIMessage
                        st.session_state.chat_history.append(
                            HumanMessage(content=f"[Image uploaded: {uploaded_image.name}]")
                        )
                        st.session_state.chat_history.append(
                            AIMessage(content=description)
                        )
                        st.success("Sent to chat!")
                except Exception as img_err:
                    st.error(f"Image analysis failed: {img_err}")

    # -----------------------------------------------------------------------
    # Video-to-Text
    # -----------------------------------------------------------------------
    with sub_tab_video:
        st.markdown("### Video Scene Analysis")
        st.info("Note: Large videos may take time as keyframes are extracted and analyzed individually.", icon="ℹ️")
        
        uploaded_video = st.file_uploader(
            "Upload a video file (MP4, MOV, WEBM)",
            type=["mp4", "mov", "webm", "avi"],
            key="video_uploader"
        )
        
        video_prompt = st.text_area(
            "Video Analysis Directive",
            value="Describe what happens in this video.",
            height=100,
            key="video_prompt"
        )
        
        col_vid_left, col_vid_right = st.columns([1, 2])
        
        with col_vid_left:
            sample_rate = st.slider("Keyframe sampling interval (seconds)", 1.0, 10.0, 2.0, 0.5)
            max_frames = st.slider("Maximum frames to process", 5, 30, 15)
            analyze_video_btn = st.button("Analyze Video", type="primary", key="video_btn")
            
        with col_vid_right:
            if uploaded_video:
                st.video(uploaded_video)
                
        if uploaded_video and analyze_video_btn:
            with st.spinner("Extracting frames and performing visual analysis..."):
                try:
                    video_bytes = uploaded_video.getvalue()
                    analysis_result = multimodal.analyze_video(
                        video_bytes=video_bytes,
                        prompt=video_prompt,
                        interval_seconds=sample_rate,
                        max_frames=max_frames
                    )
                    
                    st.success("Video Analysis Complete!")
                    st.markdown("### Video Narrative Summary:")
                    st.write(analysis_result["summary"])
                    
                    with st.expander("🖼️ View Extracted Keyframes & Timestamp Descriptions"):
                        st.write(f"Analyzed {analysis_result['frame_count']} keyframes.")
                        for desc, b64_frame in zip(analysis_result["frame_descriptions"], analysis_result["frame_images"]):
                            col_f_img, col_f_desc = st.columns([1, 3])
                            with col_f_img:
                                st.image(f"data:image/jpeg;base64,{b64_frame}", use_column_width=True)
                            with col_f_desc:
                                st.write(desc)
                except Exception as vid_err:
                    st.error(f"Video analysis failed: {vid_err}")

    # -----------------------------------------------------------------------
    # Speech-to-Text
    # -----------------------------------------------------------------------
    with sub_tab_speech:
        st.markdown("### Audio Transcription (Azure Speech SDK)")
        
        audio_source = st.radio("Select Audio Source", ["Upload File", "Microphone Widget"])
        
        audio_file = None
        if audio_source == "Upload File":
            audio_file = st.file_uploader(
                "Upload audio file (WAV, MP3, FLAC)",
                type=["wav", "mp3", "flac"],
                key="audio_uploader"
            )
        else:
            audio_file = st.audio_input("Record voice snippet")
            
        transcribe_btn = st.button("Transcribe Audio", type="primary", key="speech_btn")
        
        if audio_file and transcribe_btn:
            with st.spinner("Transcribing via Azure Speech Service..."):
                try:
                    audio_bytes = audio_file.getvalue()
                    audio_ext = "wav"
                    if hasattr(audio_file, "name") and audio_file.name:
                        audio_ext = audio_file.name.split(".")[-1]
                    
                    transcript = multimodal.transcribe_audio(
                        audio_bytes=audio_bytes,
                        audio_format=audio_ext
                    )
                    
                    st.success("Transcription complete!")
                    st.markdown("### Transcript:")
                    st.info(f"\"{transcript}\"")
                    
                    # Send to main chat option
                    if st.button("Send Transcript to Chat", key="send_transcript_chat"):
                        # Feed the transcribed text directly to the agent graph
                        inputs = {
                            "messages": st.session_state.chat_history + [HumanMessage(content=transcript)],
                            "provider": selected_provider,
                            "model_name": selected_model,
                            "retrieved_context": ""
                        }
                        with st.spinner("Sending to agent..."):
                            output = agent_graph.invoke(inputs)
                            ai_messages = [msg for msg in output["messages"] if isinstance(msg, AIMessage)]
                            if ai_messages:
                                st.session_state.chat_history.append(HumanMessage(content=transcript))
                                st.session_state.chat_history.append(ai_messages[-1])
                                st.success("Sent to chat! Check Tab 1.")
                except Exception as speech_err:
                    st.error(f"Speech transcription failed: {speech_err}")

    # -----------------------------------------------------------------------
    # Live Interactive Voice
    # -----------------------------------------------------------------------
    with sub_tab_live:
        st.markdown("### Live Voice Session")
        st.markdown(
            "Stream audio in real-time. When you pause speaking for **5 or more seconds**, "
            "the system will auto-transcribe the text and send it directly to the conversational agent."
        )
        
        # Real-time microphone processing using streamlit-webrtc
        try:
            from streamlit_webrtc import webrtc_streamer, WebRtcMode
            import av
            
            # Setup session state for live recognition response
            if "live_transcript" not in st.session_state:
                st.session_state.live_transcript = ""
            if "live_response" not in st.session_state:
                st.session_state.live_response = ""
            if "live_processor" not in st.session_state:
                st.session_state.live_processor = None
                
            def on_recognized_text(text):
                st.session_state.live_transcript = text
                # Immediately send to agent graph
                inputs = {
                    "messages": st.session_state.chat_history + [HumanMessage(content=text)],
                    "provider": selected_provider,
                    "model_name": selected_model,
                    "retrieved_context": ""
                }
                try:
                    output = agent_graph.invoke(inputs)
                    ai_messages = [msg for msg in output["messages"] if isinstance(msg, AIMessage)]
                    if ai_messages:
                        st.session_state.chat_history.append(HumanMessage(content=text))
                        st.session_state.chat_history.append(ai_messages[-1])
                        st.session_state.live_response = ai_messages[-1].content
                except Exception as ex:
                    st.session_state.live_response = f"Agent error: {ex}"
                    
            def on_partial_text(text):
                st.session_state.live_transcript = f"{text}... (speaking)"
            
            # Button to initialize / configure the processor
            if st.button("Initialize Live Voice Engine", type="secondary"):
                try:
                    st.session_state.live_processor = multimodal.WebRTCAudioProcessor(
                        on_recognized=on_recognized_text,
                        on_partial=on_partial_text,
                        silence_timeout_ms=5000
                    )
                    st.success("Voice engine initialized successfully!")
                except Exception as init_err:
                    st.error(f"Failed to initialize: {init_err}. Make sure Azure Speech credentials are set.")
            
            if st.session_state.live_processor:
                # Callback to capture audio from the stream
                def audio_callback(frame: av.AudioFrame) -> av.AudioFrame:
                    # Convert float32 or other formats to 16-bit PCM mono 16kHz
                    # WebRTC usually provides 48kHz, so we get the raw sound data
                    sound_bytes = frame.to_ndarray().tobytes()
                    # Feed PCM bytes into push stream
                    st.session_state.live_processor.push_audio(sound_bytes)
                    return frame

                # Start the WebRTC Streamer
                ctx = webrtc_streamer(
                    key="live-audio-session",
                    mode=WebRtcMode.AUDIO_ONLY,
                    audio_frame_callback=audio_callback,
                    media_stream_constraints={"video": False, "audio": True},
                    rtc_configuration={
                        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                    }
                )

                if ctx.state.playing:
                    st.session_state.live_processor.start()
                    st.success("🎤 Session Active! Speak now. Silence of 5s will trigger agent.")
                else:
                    st.session_state.live_processor.stop()
                    st.info("🔴 Session Stopped.")
                    
                # Display realtime updates
                st.divider()
                st.markdown("### Real-time Transcription:")
                st.info(st.session_state.live_transcript or "(Silence or speaking...)")
                
                st.markdown("### Agent Live Response:")
                if st.session_state.live_response:
                    st.markdown(st.session_state.live_response)
            else:
                st.warning("Please click 'Initialize Live Voice Engine' to configure connection before streaming.")
                
        except ImportError:
            st.error("streamlit-webrtc or PyAV dependency not installed. Live voice features are disabled.")

