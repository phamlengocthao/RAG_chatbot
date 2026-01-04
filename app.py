import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📘 RAG Chatbot")
st.sidebar.markdown("""
### 🔍 Chatbot hỏi đáp 

**Công nghệ sử dụng**
- FAISS (Vector DB)
- HuggingFace Embeddings
- Ollama (LLM local)

**Mô hình**
- gemma3:1b

👉 Trả lời **chỉ dựa trên tài liệu**
""")

st.sidebar.markdown("---")
st.sidebar.caption("🎓 Mini project")

# ---------------- MAIN TITLE ----------------
st.title("🤖 Chatbot RAG hỏi đáp tài liệu")
st.caption("Hỏi – đáp thông minh dựa trên tài liệu đã cung cấp")

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_system():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    llm = Ollama(
        model="gemma3:1b",
        base_url="http://localhost:11434"
    )

    return db, llm

db, llm = load_system()

# ---------------- CHAT HISTORY ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị lịch sử chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------- CHAT INPUT ----------------
question = st.chat_input("Nhập câu hỏi của bạn...")

if question:
    # Hiển thị câu hỏi người dùng
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)

    # 🔍 Retrieve
    docs = db.similarity_search(question, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    # 🧠 Prompt
    prompt = f"""
Bạn là một trợ lý AI.
Chỉ trả lời dựa trên nội dung sau, không được bịa.

Nội dung:
{context}

Câu hỏi:
{question}

Trả lời ngắn gọn, rõ ràng:
"""

    # 🤖 Generate
    with st.chat_message("assistant"):
        with st.spinner("🤖 Đang suy nghĩ..."):
            answer = llm.invoke(prompt)
            st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
