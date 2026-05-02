import os
import shutil
import time
import gc
from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import AppConfig
from .errors import ModelArchitectureError
from .server_manager import server_manager

import re
from langchain_core.documents import Document

class RAGEngine:
    def __init__(self, n_ctx: int = None, model_path: str = None, embedding_model_path: str = None):
        self.config = AppConfig()
        if n_ctx:
            self.config.n_ctx = n_ctx
        if model_path:
            self.config.model_path = model_path
        if embedding_model_path:
            self.config.embedding_model_path = embedding_model_path
        self.embeddings = self._load_embeddings()
        self.llm = self._load_llm()
        self.vector_store = self._load_vector_store()
        
    def _load_embeddings(self):
        print(f"Loading embeddings from {self.config.embedding_model_path}...")
        return HuggingFaceEmbeddings(
            model_name=self.config.embedding_model_path,
            model_kwargs={'device': self.config.embedding_device}
        )

    def _load_llm(self):
        print(f"Starting local server for LLM at {self.config.model_path}...")
        try:
            # Start the standalone server
            server_manager.start_server(
                model_path=self.config.model_path,
                n_ctx=self.config.n_ctx
            )
            
            # Initialize ChatOpenAI pointing to local server
            # Note: We must specify a model name, but local server ignores it
            self.llm = ChatOpenAI(
                base_url="http://127.0.0.1:8080/v1",
                api_key="not-needed",
                temperature=0.7,
                max_tokens=self.config.max_tokens,
                model="local-model"
            )
            print("LLM server connected successfully!")
            return self.llm
        except Exception as e:
            error_msg = str(e)
            print(f"Error starting LLM server: {error_msg}")
            raise

    def _load_vector_store(self):
        return Chroma(
            persist_directory=self.config.persist_directory,
            embedding_function=self.embeddings
        )

    def ingest_data(self, directory_path: str = None):
        """Reads markdown files from data directory and updates the vector store with custom chunking.
        WARNING: This overwrites the existing database.
        """
        # Clear existing vector store
        self._clear_vector_store()
        
        target_dir = directory_path if directory_path else self.config.data_directory
        print(f"Ingesting data from {target_dir}...")
        
        if not os.path.exists(target_dir):
            print(f"Directory not found: {target_dir}")
            return f"Directory not found: {target_dir}"

        documents = []
        
        # Initialize the text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Walk through the directory
        for root, _, files in os.walk(target_dir):
            for file in files:
                if not file.endswith(".md"):
                    continue
                    
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        content = f.read()
                except Exception as e:
                    print(f"Error reading file {file_path}: {e}")
                    continue
                
                if not content.strip():
                    continue
                    
                # Split the document into chunks
                chunks = text_splitter.split_text(content)
                
                # Prepend the filename (Document Title) to each chunk
                for i, chunk in enumerate(chunks):
                    # We inject the filename directly into the text so the LLM sees it
                    chunk_text = f"Document Title: [{file}]\n\n{chunk}"
                    
                    doc = Document(
                        page_content=chunk_text,
                        metadata={
                            "source": file_path, 
                            "chunk_index": i, 
                            "filename": file
                        }
                    )
                    documents.append(doc)
        
        if not documents:
            print("No documents found.")
            return "No documents found to ingest."

        # Add to Chroma
        self.vector_store.add_documents(documents)
        
        return f"Successfully ingested {len(documents)} chunks."

    def _clear_vector_store(self):
        """Clears the persisted vector store directory."""
        if hasattr(self, 'vector_store') and self.vector_store is not None:
            print("Clearing vector store collection...")
            try:
                self.vector_store.delete_collection()
            except Exception as e:
                print(f"Warning: Could not clear vector store collection: {e}")
            del self.vector_store
            self.vector_store = None
            gc.collect()
        
        # Re-initialize vector store
        self.vector_store = self._load_vector_store()

    def query(self, question: str, history: List[dict] = None):
        """Queries the RAG system using direct Llama model with chat history support."""
        start_time = time.time()
        
        # 1. Retrieve documents
        retriever = self.vector_store.as_retriever(search_kwargs={"k": self.config.max_sources})
        source_docs = retriever.invoke(question)
        
        # 2. Format context
        context_text = "\n\n".join([doc.page_content for doc in source_docs])
        
        # 3. Build prompt using Langchain Messages
        messages = [
            SystemMessage(content=f"{self.config.system_prompt}\n\nContext:\n{context_text}")
        ]
        
        if history:
            # Limit history to last 10 messages (5 turns) to stay within context window
            for msg in history[-10:]:
                role = msg['role']
                content = msg['content']
                if role == 'user':
                    messages.append(HumanMessage(content=content))
                elif role == 'assistant':
                    messages.append(AIMessage(content=content))
        
        # Add current question
        messages.append(HumanMessage(content=question))
        
        # 4. Generate response using OpenAI API connected to local server
        response = self.llm.invoke(messages)
        answer = response.content.strip()
        
        processing_time = (time.time() - start_time) * 1000
        
        # Format result
        result = {
            'result': answer,
            'source_documents': source_docs,
            'processing_time_ms': processing_time
        }
        
        return result

    def unload(self):
        """Explicitly unloads the model and frees memory."""
        print("Unloading model...")
        
        # Close vector store first
        if hasattr(self, 'vector_store') and self.vector_store is not None:
            try:
                self.vector_store._client.reset()
            except Exception:
                pass
            del self.vector_store
            self.vector_store = None
        
        # Unload embeddings
        if hasattr(self, 'embeddings'):
            del self.embeddings
        
        # Unload LLM
        if hasattr(self, 'llm'):
            del self.llm
            
        # Stop standalone server
        try:
            server_manager.stop_server()
        except Exception:
            pass
        
        # Force garbage collection
        gc.collect()
        
        # Clear CUDA cache if available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass
        
        print("Model unloaded.")
