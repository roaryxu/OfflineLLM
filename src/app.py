import streamlit as st
import os
import sys
import tkinter as tk
from tkinter import filedialog

# Add src to path so we can import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gc
from src.rag_engine import RAGEngine
from src.config import AppConfig
from src.errors import ModelArchitectureError

st.set_page_config(page_title="OfflineLLM RAG", layout="wide")

def get_engine(n_ctx_val: int, model_path_val: str, embedding_model_path_val: str):
    # Check if engine exists in session state
    if 'rag_engine' not in st.session_state:
        st.session_state.rag_engine = RAGEngine(n_ctx=n_ctx_val, model_path=model_path_val, embedding_model_path=embedding_model_path_val)
        st.session_state.current_n_ctx = n_ctx_val
        st.session_state.current_model_path = model_path_val
        st.session_state.current_embedding_model_path = embedding_model_path_val
        return st.session_state.rag_engine
    
    # Check if config has changed
    if (st.session_state.current_n_ctx != n_ctx_val or 
        st.session_state.get('current_model_path') != model_path_val or
        st.session_state.get('current_embedding_model_path') != embedding_model_path_val):
        print(f"Engine configuration changed. Reloading...")
        
        # Explicitly unload the old engine
        st.session_state.rag_engine.unload()
        del st.session_state.rag_engine
        gc.collect()
        
        # Create new engine
        st.session_state.rag_engine = RAGEngine(n_ctx=n_ctx_val, model_path=model_path_val, embedding_model_path=embedding_model_path_val)
        st.session_state.current_n_ctx = n_ctx_val
        st.session_state.current_model_path = model_path_val
        st.session_state.current_embedding_model_path = embedding_model_path_val
        
    return st.session_state.rag_engine

def main():
    st.title("🔒 OfflineLLM RAG Chatbot")
    st.markdown("### Private, Local, Secure")
    
    # Custom CSS for tighter sidebar
    st.markdown("""
        <style>
            [data-testid="stSidebarNav"] {padding-top: 0rem;}
            [data-testid="stSidebar"] .block-container {padding-top: 1rem; padding-bottom: 0rem;}
            .st-emotion-cache-1vt4y6f {margin-top: -1rem;} /* Tighten top space */
            hr {margin: 0.5rem 0px !important;} /* Thinner margins for dividers */
        </style>
    """, unsafe_allow_html=True)

    # Sidebar - Logo & Branding
    logo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "logo.png")
    if os.path.exists(logo_path):
        st.sidebar.image(logo_path, width=150)
    st.sidebar.markdown("---")
    st.sidebar.header("Settings")
    config = AppConfig()
    
    # Model Path
    st.sidebar.markdown("### Model Path")
    col_m1, col_m2 = st.sidebar.columns([0.8, 0.2])
    with col_m1:
        model_path_val = st.text_input("Model Path", value=config.model_path, label_visibility="collapsed")
    with col_m2:
        if st.button("📂", key="browse_model", help="Browse Model File"):
            try:
                root = tk.Tk()
                root.withdraw()
                root.wm_attributes('-topmost', 1)
                file_path = filedialog.askopenfilename(master=root, filetypes=[("GGUF Files", "*.gguf"), ("All Files", "*.*")])
                root.destroy()
                if file_path:
                    config.model_path = file_path
                    config.save_config()
                    st.rerun()
            except Exception as e:
                st.error(f"Could not open file picker: {e}")

    # Embedding Model Path
    st.sidebar.markdown("### Embedding Model Path")
    col_e1, col_e2 = st.sidebar.columns([0.8, 0.2])
    with col_e1:
        embedding_model_path_val = st.text_input("Embedding Model Path", value=config.embedding_model_path, label_visibility="collapsed")
    with col_e2:
        if st.button("📂", key="browse_embedding", help="Browse Embedding Model Folder"):
            try:
                root = tk.Tk()
                root.withdraw()
                root.wm_attributes('-topmost', 1)
                folder_path = filedialog.askdirectory(master=root)
                root.destroy()
                if folder_path:
                    config.embedding_model_path = folder_path
                    config.save_config()
                    st.rerun()
            except Exception as e:
                st.error(f"Could not open folder picker: {e}")
    
    # Context Window
    # 128k = 131072, but user might find 131k confusing. 
    # We will compute the label to show "128k" etc.
    n_ctx_val = st.sidebar.slider(
        "Context Window (Tokens)",
        min_value=512,
        max_value=128000,
        value=config.n_ctx,
        step=512,
        help="Size of the context window. 2048 is standard. 8192+ requires good GPU. Max is 128,000 (128k)."
    )
    
    # Generation Settings
    st.sidebar.markdown("### Generation Settings")
    max_tokens_val = st.sidebar.number_input(
        "Max Tokens", 
        min_value=128, 
        max_value=32768, 
        value=config.max_tokens,
        step=128,
        help="Max number of tokens to generate. Higher values allow longer responses but take longer. **High values may cause Out of Memory errors on lower-end GPUs.**"
    )
    
    max_sources_val = st.sidebar.number_input(
        "Max Sources",
        min_value=1,
        max_value=999,
        value=config.max_sources,
        step=1,
        help="Number of document chunks to retrieve. More chunks = more context, but slower. **Too many sources can exceed context window or GPU memory.**"
    )
    
    st.sidebar.markdown("### Data Pipeline Settings")
    chunk_size_val = st.sidebar.number_input(
        "Chunk Size",
        min_value=100,
        max_value=10000,
        value=config.chunk_size,
        step=100,
        help="Maximum size of document chunks (in characters)."
    )
    
    chunk_overlap_val = st.sidebar.number_input(
        "Chunk Overlap",
        min_value=0,
        max_value=2000,
        value=config.chunk_overlap,
        step=50,
        help="Number of overlapping characters between chunks to preserve context."
    )
    
    system_prompt_val = st.sidebar.text_area(
        "System Prompt",
        value=config.system_prompt,
        height=150,
        help="The instruction given to the AI before the user's question."
    )
    
    # Data Directory Selection
    st.sidebar.markdown("### Data Directory")
    col1, col2 = st.sidebar.columns([0.8, 0.2])
    with col1:
        data_dir_val = st.text_input(
            "Data Directory", 
            value=config.data_directory,
            label_visibility="collapsed"
        )
    with col2:
        if st.button("📂", key="browse_data", help="Browse Folder"):
            try:
                root = tk.Tk()
                root.withdraw()
                root.wm_attributes('-topmost', 1)
                folder_path = filedialog.askdirectory(master=root)
                root.destroy()
                if folder_path:
                    config.data_directory = folder_path
                    config.save_config()
                    st.rerun()
            except Exception as e:
                st.error(f"Could not open folder picker: {e}")
                
    # Check for config changes and save
    if (model_path_val != config.model_path or
        embedding_model_path_val != config.embedding_model_path or
        n_ctx_val != config.n_ctx or
        max_tokens_val != config.max_tokens or
        max_sources_val != config.max_sources or
        chunk_size_val != config.chunk_size or
        chunk_overlap_val != config.chunk_overlap or
        system_prompt_val != config.system_prompt or
        data_dir_val != config.data_directory):
        
        config.model_path = model_path_val
        config.embedding_model_path = embedding_model_path_val
        config.n_ctx = n_ctx_val
        config.max_tokens = max_tokens_val
        config.max_sources = max_sources_val
        config.chunk_size = chunk_size_val
        config.chunk_overlap = chunk_overlap_val
        config.system_prompt = system_prompt_val
        config.data_directory = data_dir_val
        config.save_config()
    
    if st.sidebar.button("🔄 Update Data Source"):
        with st.spinner("Ingesting data... This may take a while."):
            try:
                engine = get_engine(n_ctx_val, model_path_val, embedding_model_path_val)
                result = engine.ingest_data(directory_path=config.data_directory)
                st.sidebar.success(result)
            except ModelArchitectureError as e:
                st.sidebar.error(f"⚠️ **{e}**")
                st.sidebar.info("Please run the `update_backend.bat` script located in the application folder to update your inference engine, then restart the app.")
            except Exception as e:
                error_msg = str(e)
                if "failed to load" in error_msg.lower() or "memory" in error_msg.lower():
                    st.sidebar.error("⚠️ **Model failed to load.** Try reducing 'Context Window' in the settings above.")
                else:
                    st.sidebar.error(f"Error ingesting data: {error_msg}")

    # Main Chat Interface
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            try:
                engine = get_engine(n_ctx_val, model_path_val, embedding_model_path_val)
                
                # Update engine config with sidebar values
                engine.config.max_tokens = config.max_tokens
                engine.config.max_sources = config.max_sources
                engine.config.system_prompt = config.system_prompt
                engine.config.chunk_size = config.chunk_size
                engine.config.chunk_overlap = config.chunk_overlap
                
                with st.spinner("Thinking..."):
                    # Pass all messages except the one we just added (the current question)
                    result = engine.query(prompt, history=st.session_state.messages[:-1])
                    answer = result['result']
                    sources = result['source_documents']
                
                full_response = answer
                
                message_placeholder.markdown(full_response)
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": full_response
                })
                
            except ModelArchitectureError as e:
                st.error(f"⚠️ **{e}**")
                st.info("Please run the `update_backend.bat` script located in the application folder to update your inference engine, then restart the app.")
            except Exception as e:
                error_msg = str(e)
                if "memory" in error_msg.lower() or "allocation" in error_msg.lower() or "oom" in error_msg.lower():
                    st.error("⚠️ **Out of Memory Error detected.** Please try lowering 'Max Tokens' or 'Max Sources' in the sidebar settings.")
                    with st.expander("Error Details"):
                        st.code(error_msg)
                else:
                    if "exceeds context window" in error_msg.lower():
                        st.error("⚠️ **Context Limit Reached.** Please increase 'Context Window' in the sidebar or reduce 'Max Sources'.")
                    else:
                        st.error(f"An error occurred: {error_msg}")

if __name__ == "__main__":
    main()
