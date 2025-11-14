"""Streamlit UI for Enhanced RAG System."""

import os
import sys
import tempfile
import time
import logging
from pathlib import Path

import streamlit as st
from streamlit_chat import message

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.core.rag_engine import RAGEngine
from src.memory.session_manager import ChatHistoryManager

logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Enhanced RAG System - Vietnamese Optimized",
    page_icon="🇻🇳",
    layout="wide"
)


def display_messages():
    """Display chat history."""
    st.subheader("💬 Lịch sử hội thoại")
    for i, (msg, is_user) in enumerate(st.session_state["messages"]):
        message(msg, is_user=is_user, key=str(i))
    st.session_state["thinking_spinner"] = st.empty()


def process_input():
    """Process user input and generate response."""
    if st.session_state["user_input"] and len(st.session_state["user_input"].strip()) > 0:
        user_text = st.session_state["user_input"].strip()

        with st.session_state["thinking_spinner"], st.spinner("🤔 Đang suy nghĩ..."):
            try:
                agent_text, sources = st.session_state["rag_engine"].ask(
                    user_text,
                    k=st.session_state["retrieval_k"],
                    score_threshold=st.session_state["retrieval_threshold"],
                )

                # Add source information
                if sources:
                    source_text = "\n\n**Nguồn:** " + ", ".join(sources)
                    agent_text += source_text

            except ValueError as e:
                agent_text = f"❌ Lỗi: {str(e)}"
            except Exception as e:
                agent_text = f"❌ Đã xảy ra lỗi: {str(e)}"
                logger.error(f"Error processing input: {e}")

        st.session_state["messages"].append((user_text, True))
        st.session_state["messages"].append((agent_text, False))


def read_and_save_file():
    """Handle file upload and ingestion."""
    st.session_state["rag_engine"].clear()
    st.session_state["messages"] = []
    st.session_state["user_input"] = ""
    st.session_state["document_summary"] = ""

    file_info = []
    temp_files = []

    for file in st.session_state["file_uploader"]:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.name}") as tf:
            tf.write(file.getbuffer())
            file_info.append((tf.name, file.name))
            temp_files.append(tf.name)

    if file_info:
        with st.session_state["ingestion_spinner"], st.spinner(f"📄 Đang xử lý {len(file_info)} tài liệu..."):
            try:
                t0 = time.time()
                stats = st.session_state["rag_engine"].ingest(file_info, preprocess=True)
                t1 = time.time()

                st.success(
                    f"✅ Đã xử lý thành công {stats['valid_files']}/{stats['total_files']} tài liệu "
                    f"({stats['total_chunks']} chunks) trong {t1 - t0:.2f}s"
                )

                # Generate document summary
                with st.spinner("📝 Đang tạo tóm tắt..."):
                    summary = st.session_state["rag_engine"].get_document_summary()
                    st.session_state["document_summary"] = summary

            except Exception as e:
                st.error(f"❌ Lỗi khi xử lý tài liệu: {e}")
                logger.error(f"Ingestion error: {e}", exc_info=True)
            finally:
                # Clean up temporary files
                for temp_file in temp_files:
                    try:
                        os.remove(temp_file)
                    except Exception as e:
                        logger.warning(f"Could not remove temp file {temp_file}: {e}")


def main():
    """Main application function."""
    # Initialize session state
    if "rag_engine" not in st.session_state:
        st.session_state["messages"] = []
        st.session_state["document_summary"] = ""

        try:
            with st.spinner("🚀 Đang khởi tạo hệ thống..."):
                # Initialize RAG engine
                st.session_state["rag_engine"] = RAGEngine(
                    config_path="config/config.json"
                )

                # Initialize history manager
                st.session_state["history_manager"] = ChatHistoryManager()

                # Get engine stats
                stats = st.session_state["rag_engine"].get_stats()
                logger.info(f"RAG Engine initialized: {stats}")

        except Exception as e:
            st.error(f"❌ Không thể khởi tạo ứng dụng: {e}")
            logger.error(f"Initialization failed: {e}", exc_info=True)
            st.stop()

    # Header
    st.title("🇻🇳 Enhanced RAG System")
    st.markdown("*Hệ thống RAG tối ưu cho tiếng Việt với GPU support*")

    # Display system info
    stats = st.session_state["rag_engine"].get_stats()
    with st.expander("ℹ️ Thông tin hệ thống", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🤖 Model Embedding", stats['embedding_model'].split('/')[-1])
        with col2:
            st.metric("⚡ Device", stats['device'].upper())
        with col3:
            st.metric("📐 Dimension", stats['embedding_dimension'])

    # Sidebar
    with st.sidebar:
        st.header("📁 Tải lên tài liệu")
        st.file_uploader(
            "Chọn tài liệu (PDF, DOCX, TXT, MD, PY, HTML)",
            type=["pdf", "doc", "docx", "txt", "md", "py", "html", "css", "js", "json"],
            key="file_uploader",
            on_change=read_and_save_file,
            accept_multiple_files=True,
            help="Hỗ trợ nhiều định dạng tài liệu và code"
        )

        st.session_state["ingestion_spinner"] = st.empty()

        st.header("⚙️ Cài đặt")
        st.session_state["retrieval_k"] = st.slider(
            "Số lượng kết quả (k)",
            min_value=1, max_value=15, value=5,
            help="Số lượng đoạn văn bản liên quan được truy xuất"
        )
        st.session_state["retrieval_threshold"] = st.slider(
            "Ngưỡng độ tương đồng",
            min_value=0.0, max_value=1.0, value=0.2, step=0.05,
            help="Ngưỡng cao hơn = kết quả liên quan hơn nhưng ít hơn"
        )

        # Chat History Management
        st.header("💾 Quản lý lịch sử")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("💾 Lưu", use_container_width=True):
                try:
                    session_data = st.session_state["rag_engine"].memory.export_conversation()
                    st.session_state["history_manager"].save_session(session_data)
                    st.success("✅ Đã lưu!")
                except Exception as e:
                    st.error(f"❌ Lỗi: {e}")

        with col2:
            if st.button("🗑️ Xóa", use_container_width=True):
                st.session_state["messages"] = []
                st.session_state["document_summary"] = ""
                st.session_state["rag_engine"].clear()
                st.rerun()

        # Session History
        sessions = st.session_state["history_manager"].list_sessions()
        if sessions:
            st.subheader("📜 Phiên trước")
            for session in sessions[:5]:
                with st.expander(f"💬 {session['session_id'][:20]}... ({session['message_count']} tin)"):
                    st.write(f"📅 **Tạo:** {session['created_at'][:19]}")
                    st.write(f"💬 **Xem trước:** {session['preview'][:100]}...")

                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("📂 Tải", key=f"load_{session['session_id']}"):
                            try:
                                loaded_session = st.session_state["history_manager"].load_session(session['session_id'])
                                st.session_state["messages"] = [
                                    (msg['content'], msg['type'] == 'human')
                                    for msg in loaded_session['messages']
                                ]
                                st.rerun()
                            except Exception as e:
                                st.error(f"❌ Lỗi: {e}")

                    with col2:
                        if st.button("🗑️", key=f"delete_{session['session_id']}"):
                            try:
                                st.session_state["history_manager"].delete_session(session['session_id'])
                                st.rerun()
                            except Exception as e:
                                st.error(f"❌ Lỗi: {e}")

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        # Document summary
        if st.session_state["document_summary"]:
            with st.expander("📊 Tóm tắt tài liệu", expanded=True):
                st.markdown(st.session_state["document_summary"])

        # Chat interface
        display_messages()

        # Input
        st.text_input(
            "💬 Đặt câu hỏi về tài liệu...",
            key="user_input",
            on_change=process_input,
            placeholder="Nhập câu hỏi và nhấn Enter"
        )

    with col2:
        # Statistics
        st.header("📈 Thống kê")
        if hasattr(st.session_state["rag_engine"], 'documents') and st.session_state["rag_engine"].documents:
            docs = st.session_state["rag_engine"].documents
            st.metric("📄 Tài liệu", len(set(doc.metadata.get('source_file', 'unknown') for doc in docs)))
            st.metric("📝 Phần", len(docs))
            total_chars = sum(len(doc.page_content) for doc in docs)
            st.metric("🔤 Ký tự", f"{total_chars:,}")

            # Vietnamese documents
            vn_count = sum(1 for doc in docs if doc.metadata.get('is_vietnamese', False))
            if vn_count > 0:
                st.metric("🇻🇳 Tài liệu tiếng Việt", vn_count)

        st.header("ℹ️ Định dạng hỗ trợ")
        st.markdown("""
        - **📄 PDF** - Tài liệu PDF
        - **📝 DOCX** - Word documents
        - **📋 TXT** - File văn bản
        - **📑 MD** - Markdown
        - **🐍 PY** - Python code
        - **🌐 HTML** - Trang web
        - **🎨 CSS** - Stylesheets
        - **⚡ JS** - JavaScript
        """)


if __name__ == "__main__":
    main()
