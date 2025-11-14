# 🇻🇳 Enhanced RAG System - Vietnamese Optimized

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red.svg)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)](https://langchain.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.0.0-orange.svg)](https://www.trychroma.com)
[![GPU](https://img.shields.io/badge/GPU-Supported-brightgreen.svg)](https://pytorch.org/)

Hệ thống RAG (Retrieval-Augmented Generation) chuyên nghiệp được tối ưu hóa cho tiếng Việt với hỗ trợ GPU acceleration và cấu trúc module hiện đại.

## ✨ Tính năng nổi bật

### 🚀 V2.0 - Professional Refactoring
- **Cấu trúc module chuyên nghiệp**: Tổ chức code theo best practices
- **Tối ưu cho tiếng Việt**: Vietnamese text preprocessing và optimized embeddings
- **GPU Acceleration**: Tự động phát hiện và sử dụng GPU nếu có
- **ChromaDB 1.0.0**: Vector database ổn định và hiệu suất cao
- **Type hints & Documentation**: Code rõ ràng, dễ maintain

### 📚 Document Processing
- **Đa dạng định dạng**: PDF, DOCX, TXT, MD, PY, HTML, CSS, JS, JSON
- **Encoding tự động**: Phát hiện và xử lý encoding cho tiếng Việt
- **Chunking thông minh**: Vietnamese-optimized text splitting
- **Error handling**: Robust document loading với fallback mechanisms

### 🤖 AI & Embeddings
- **Vietnamese-first models**: Ưu tiên models tối ưu cho tiếng Việt
- **GPU support**: Tự động sử dụng CUDA nếu có
- **Multi-provider LLM**: Groq, Google Gemini, OpenRouter
- **Conversation memory**: Lưu trữ ngữ cảnh hội thoại

### 🎨 User Interface
- **Streamlit modern**: Giao diện thân thiện, responsive
- **Session management**: Lưu/khôi phục chat sessions
- **Real-time stats**: Hiển thị thông tin hệ thống và GPU
- **Source attribution**: Truy vết nguồn thông tin

## 🏗️ Kiến trúc hệ thống

### Cấu trúc thư mục mới (V2.0)

```
enhanced-rag-system/
├── src/                                # Source code chính
│   ├── core/                          # Core RAG functionality
│   │   ├── embeddings.py              # GPU-accelerated embeddings
│   │   └── rag_engine.py              # Enhanced RAG engine
│   ├── preprocessing/                 # Text preprocessing
│   │   └── vietnamese.py              # Vietnamese text processing
│   ├── loaders/                       # Document loading
│   │   └── document_loader.py         # Multi-format loaders
│   ├── memory/                        # Memory & sessions
│   │   ├── chat_memory.py             # Conversation memory
│   │   └── session_manager.py         # Session persistence
│   ├── llm/                           # LLM integrations
│   │   └── providers.py               # Multi-provider support
│   ├── ui/                            # User interface
│   │   └── streamlit_app.py           # Streamlit application
│   └── utils/                         # Utilities
│       ├── config.py                  # Configuration management
│       └── encoding.py                # Encoding detection
├── config/                            # Configuration files
│   ├── config.json                    # System config
│   └── prompt.json                    # Prompt templates
├── tests/                             # Test files (future)
├── run.py                             # Entry point
├── setup.py                           # Package setup
├── requirements.txt                   # Dependencies
├── .env.example                       # Environment template
├── .gitignore                         # Git ignore rules
└── README.md                          # This file
```

### Luồng xử lý

```mermaid
graph TB
    A[User] --> B[Streamlit UI]
    B --> C[RAG Engine]
    C --> D[Vietnamese Text Processor]
    C --> E[Enhanced Embeddings GPU]
    C --> F[Document Loader]
    E --> G[ChromaDB 1.0.0]
    C --> H[LLM Provider]
    C --> I[Memory Manager]

    D --> |Preprocessing| E
    F --> |Load & Split| D
    G --> |Vector Search| C
    H --> |Generate| C
    I --> |Context| C
```

## 🔧 Cài đặt

### Prerequisites

- Python 3.8+
- (Optional) NVIDIA GPU với CUDA cho GPU acceleration
- API key từ một trong các LLM providers

### Bước 1: Clone repository

```bash
git clone https://github.com/ngoquytuan/enhanced-rag-system.git
cd enhanced-rag-system
```

### Bước 2: Tạo virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Bước 3: Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**Lưu ý GPU**: Nếu bạn có GPU, PyTorch sẽ tự động phát hiện CUDA. Để cài đặt PyTorch với CUDA cụ thể:

```bash
# For CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### Bước 4: Cấu hình environment

Copy `.env.example` thành `.env` và điền API keys:

```bash
cp .env.example .env
```

Chỉnh sửa `.env`:

```env
# Chọn LLM provider
LLM_PROVIDER=groq
MODEL_NAME=llama-3.1-70b-versatile

# API Keys
GROQ_API_KEY=your_groq_api_key_here
# GOOGLE_API_KEY=your_google_api_key_here
# OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### Bước 5: Kiểm tra config

Các file config đã sẵn trong `config/`:
- `config.json`: Cấu hình hệ thống
- `prompt.json`: Template prompts

## 🚀 Sử dụng

### Khởi chạy ứng dụng

```bash
python run.py
```

Hoặc trực tiếp với streamlit:

```bash
streamlit run src/ui/streamlit_app.py
```

Truy cập: `http://localhost:8501`

### Hướng dẫn sử dụng nhanh

1. **Upload tài liệu**: Click "Chọn tài liệu" trong sidebar
2. **Đợi xử lý**: Hệ thống sẽ tự động:
   - Phát hiện encoding
   - Preprocess text (nếu là tiếng Việt)
   - Tạo embeddings (sử dụng GPU nếu có)
   - Lưu vào ChromaDB
3. **Đặt câu hỏi**: Nhập câu hỏi và nhấn Enter
4. **Xem kết quả**: Câu trả lời kèm nguồn tham khảo

## 🎯 Tối ưu hóa cho tiếng Việt

### Vietnamese Text Processing

Hệ thống tự động áp dụng các xử lý đặc biệt cho văn bản tiếng Việt:

- **Unicode normalization**: NFC normalization cho ký tự Việt
- **Smart text splitting**: Tách văn bản theo cấu trúc tiếng Việt
- **Diacritic handling**: Xử lý đúng dấu tiếng Việt
- **Auto-detection**: Tự động nhận biết văn bản tiếng Việt

### Embedding Models

Models được ưu tiên cho tiếng Việt (theo thứ tự):

1. `keepitreal/vietnamese-sbert` - Chuyên biệt cho tiếng Việt
2. `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` - Multilingual tốt
3. `intfloat/multilingual-e5-base` - Hiệu suất cao

Hệ thống tự động fallback nếu model không khả dụng.

## ⚡ GPU Acceleration

### Tự động phát hiện GPU

Hệ thống tự động:
- Phát hiện CUDA availability
- Kiểm tra GPU usability
- Fallback về CPU nếu cần
- Hiển thị thông tin GPU trong UI

### Thông tin GPU

Trong UI, xem:
- Device đang sử dụng (CUDA/CPU)
- Tên GPU
- Memory available

### Force CPU (nếu cần)

Trong `.env`:
```env
DEVICE=cpu
```

## 📊 Configuration

### config/config.json

```json
{
  "embedding_model": "keepitreal/vietnamese-sbert",
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "chroma_persist_directory": "chroma_db",
  "pipeline": "enhanced_rag"
}
```

### config/prompt.json

```json
{
  "prompt_template": "Bạn là trợ lý AI thông minh...\n\nNgữ cảnh:\n{context}\n\nLịch sử:\n{chat_history}\n\nCâu hỏi: {question}"
}
```

## 🧪 Testing

```bash
# Run tests (khi có)
pytest tests/

# Check code style
black src/
flake8 src/
```

## 🐛 Troubleshooting

### GPU không được nhận

```bash
# Kiểm tra CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Cài đặt lại PyTorch với CUDA
pip install torch --force-reinstall --index-url https://download.pytorch.org/whl/cu118
```

### ChromaDB errors

```bash
# Xóa database cũ
rm -rf chroma_db
```

### Import errors

```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## 📈 Performance Tips

1. **GPU**: Sử dụng GPU giảm thời gian embedding 5-10x
2. **Chunk size**:
   - Nhỏ hơn (500-800) = chính xác hơn
   - Lớn hơn (1000-1500) = nhanh hơn
3. **Retrieval k**: 3-5 là optimal cho hầu hết cases
4. **Model size**: Trade-off giữa quality và speed

## 🤝 Contributing

1. Fork repository
2. Tạo feature branch: `git checkout -b feature/AmazingFeature`
3. Commit changes: `git commit -m 'Add AmazingFeature'`
4. Push: `git push origin feature/AmazingFeature`
5. Mở Pull Request

## 📝 Changelog

### V2.0.0 (2024)
- ✨ Complete refactoring với module structure chuyên nghiệp
- 🇻🇳 Vietnamese text processing và optimization
- ⚡ GPU acceleration support
- 📦 ChromaDB 1.0.0 integration
- 🎨 Improved UI với Vietnamese language
- 📚 Enhanced documentation

### V1.0.0
- Initial release với basic RAG functionality

## 📄 License

Distributed under the MIT License.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com) - LLM application framework
- [Sentence Transformers](https://www.sbert.net) - Embedding models
- [ChromaDB](https://www.trychroma.com) - Vector database
- [Streamlit](https://streamlit.io) - Web UI framework
- [PyTorch](https://pytorch.org) - Deep learning framework

## 📞 Support

- 🐛 Issues: [GitHub Issues](https://github.com/ngoquytuan/enhanced-rag-system/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/ngoquytuan/enhanced-rag-system/discussions)

---

⭐ **Star this repo if you find it useful!**

Made with ❤️ for the Vietnamese AI community
