import streamlit as st
import requests
import os
from typing import List, Dict, Any
from streamlit.runtime.uploaded_file_manager import UploadedFile

# --- Configuration ---
API_URL = os.getenv("API_URL", "http://localhost:8000")

# --- Page Config ---
st.set_page_config(
    page_title="RAG Q&A Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #1E88E5; text-align: center; margin-bottom: 2rem;}
    .source-box {background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; margin-top: 1rem; border-left: 4px solid #1E88E5;}
</style>
""", unsafe_allow_html=True)

# --- API Client ---
class APIClient:
    def __init__(self, base_url: str):
        self.base_url = base_url

    def check_status(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/")
            return response.status_code == 200 and response.json().get("status") == "active"
        except requests.RequestException:
            return False

    def upload_documents(self, files: List[UploadedFile]) -> Dict[str, Any]:
        files_data = [('files', (f.name, f.getvalue(), f.type)) for f in files]
        try:
            response = requests.post(f"{self.base_url}/upload", files=files_data, timeout=300)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            return {"error": str(e)}

    def query_documents(self, question: str, top_k: int) -> Dict[str, Any]:
        try:
            response = requests.post(f"{self.base_url}/query", json={"question": question, "top_k": top_k}, timeout=120)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            return {"error": str(e)}

    def get_stats(self) -> Dict[str, Any]:
        try:
            response = requests.get(f"{self.base_url}/stats")
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return {"document_count": 0, "status": "unavailable"}

    def clear_database(self) -> Dict[str, Any]:
        try:
            response = requests.delete(f"{self.base_url}/clear")
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            return {"error": str(e)}

# --- Initialization ---
api = APIClient(API_URL)

if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'api_status' not in st.session_state:
    st.session_state.api_status = api.check_status()
if 'doc_count' not in st.session_state:
    st.session_state.doc_count = 0

# --- Helper Functions ---
def refresh_stats():
    st.session_state.api_status = api.check_status()
    if st.session_state.api_status:
        stats = api.get_stats()
        st.session_state.doc_count = stats.get('document_count', 0)

# --- UI Components ---
def sidebar() -> int:
    with st.sidebar:
        st.header("📚 Document Management")

        # Status & Stats
        if st.session_state.api_status:
            st.success("✅ API Connected")
            st.metric("Documents in DB", st.session_state.doc_count)
        else:
            st.error("❌ API Disconnected")
            st.warning("Ensure backend is running.")
        
        # if st.button("🔄 Refresh Connection & Stats"):
        #     refresh_stats()
        #     st.experimental_rerun()

        st.divider()

        # File Upload
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, or TXT files",
            type=['pdf', 'docx', 'txt'],
            accept_multiple_files=True
        )
        if uploaded_files and st.button("📤 Upload Documents", type="primary"):
            with st.spinner("Processing documents..."):
                result = api.upload_documents(uploaded_files)
                if 'error' in result:
                    st.error(f"Upload failed: {result['error']}")
                else:
                    st.success(f"{result.get('message', 'Success')}")
                    refresh_stats()
        
        st.divider()

        # Settings
        st.subheader("⚙️ Settings")
        top_k = st.slider("Number of relevant chunks", 1, 10, 3)

        st.divider()

        # Clear Database
        if st.button("🗑️ Clear Database"):
            if st.session_state.doc_count > 0:
                with st.spinner("Clearing database..."):
                    result = api.clear_database()
                    if 'error' in result:
                        st.error(f"Failed to clear: {result['error']}")
                    else:
                        st.success("Database cleared!")
                        st.session_state.messages = []
                        refresh_stats()
            else:
                st.info("Database is already empty.")
        
        return top_k

def chat_interface(top_k: int):
    st.markdown('<p class="main-header">🤖 RAG Q&A Chatbot</p>', unsafe_allow_html=True)

    if not st.session_state.api_status:
        st.error("⚠️ Cannot connect to API. Please start the backend first.")
        st.code("uvicorn main:app --reload", language="bash")
        return

    # Display chat messages
    for message in st.session_state.messages:
        role = message.get("role", "assistant")
        if role not in ["user", "assistant"]:
            role = "assistant"

        with st.chat_message(role):
            st.markdown(message.get("content", ""))
            if "sources" in message:
                with st.expander("📄 View Sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(
                            f"<div class='source-box'><b>Source {i}:</b> {source['metadata'].get('source', 'N/A')}<br>"
                            f"<b>Content:</b> {source['content']}</div>",
                            unsafe_allow_html=True
                        )

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        if st.session_state.doc_count == 0:
            st.warning("⚠️ Please upload documents first!")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"), st.spinner("Thinking..."):
            response = api.query_documents(prompt, top_k)
            if 'error' in response:
                bot_message = f"Sorry, an error occurred: {response['error']}"
                st.error(bot_message)
            else:
                bot_message = response.get('answer', "I couldn't find an answer.")
                sources = response.get('sources', [])
                st.markdown(bot_message)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": bot_message,
                    "sources": sources
                })

# --- Main App --- 
def main():
    refresh_stats()
    top_k = sidebar()
    chat_interface(top_k)

if __name__ == "__main__":
    main()
