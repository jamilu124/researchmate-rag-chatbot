import os
import uuid
import tempfile
import json
import time
from datetime import datetime
from typing import List, Dict

import streamlit as st
from dotenv import load_dotenv
from google import genai
import chromadb
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =========================
# Load .env file
# =========================
load_dotenv()

try:
    GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY"))
    GEMINI_MODEL = st.secrets.get("GEMINI_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
except Exception:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

# =========================
# Streamlit page setup
# =========================
st.set_page_config(
    page_title="ResearchMate: AI Document Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 ResearchMate: AI Document Assistant using RAG")
st.write(
    "Upload academic PDFs or TXT documents, build a searchable knowledge base, "
    "and ask questions based on the uploaded content."
)


# =========================
# Check Gemini API key
# =========================
if not GEMINI_API_KEY or GEMINI_API_KEY == "paste_your_api_key_here":
    st.error("Please add your real Gemini API key inside the .env file.")
    st.stop()


# =========================
# Gemini client
# =========================
client = genai.Client(api_key=GEMINI_API_KEY)


# =========================
# ChromaDB setup
# =========================
chroma_client = chromadb.PersistentClient(path="./chroma_db")
COLLECTION_NAME = "researchmate_documents"

def reset_collection():
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    return chroma_client.get_or_create_collection(name=COLLECTION_NAME)


def get_collection():
    return chroma_client.get_or_create_collection(name=COLLECTION_NAME)


# =========================
# Extract text from PDF
# =========================
def extract_text_from_pdf(uploaded_file) -> List[Dict]:
    documents = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_path = temp_file.name

    reader = PdfReader(temp_path)

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append({
                "text": text,
                "source": uploaded_file.name,
                "page": page_number
            })

    os.remove(temp_path)
    return documents


# =========================
# Extract text from TXT
# =========================
def extract_text_from_txt(uploaded_file) -> List[Dict]:
    text = uploaded_file.read().decode("utf-8", errors="ignore")

    return [{
        "text": text,
        "source": uploaded_file.name,
        "page": 1
    }]


# =========================
# Load uploaded files
# =========================
def load_uploaded_files(uploaded_files) -> List[Dict]:
    all_documents = []

    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name.lower()

        if file_name.endswith(".pdf"):
            all_documents.extend(extract_text_from_pdf(uploaded_file))

        elif file_name.endswith(".txt"):
            all_documents.extend(extract_text_from_txt(uploaded_file))

        else:
            st.warning(f"Unsupported file type: {uploaded_file.name}")

    return all_documents


# =========================
# Split documents into chunks
# =========================
def split_documents(documents: List[Dict]) -> List[Dict]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = []

    for doc in documents:
        split_texts = text_splitter.split_text(doc["text"])

        for chunk_index, chunk_text in enumerate(split_texts):
            chunks.append({
                "text": chunk_text,
                "source": doc["source"],
                "page": doc["page"],
                "chunk_index": chunk_index
            })

    return chunks


# =========================
# Store chunks in ChromaDB
# =========================
def store_chunks_in_chromadb(chunks: List[Dict]):
    collection = reset_collection()

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(str(uuid.uuid4()))
        documents.append(chunk["text"])
        metadatas.append({
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"]
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    return len(chunks)


# =========================
# Retrieve relevant chunks
# =========================
def retrieve_relevant_chunks(question: str, n_results: int = 5):
    collection = get_collection()

    results = collection.query(
        query_texts=[question],
        n_results=n_results
    )

    return results


# =========================
# Generate answer using Gemini
# =========================
def format_recent_chat_history(messages, max_messages: int = 6):
    """
    Create a short conversation history.
    This helps the chatbot understand follow-up questions.
    """
    recent_messages = messages[-max_messages:]
    formatted_history = []

    for message in recent_messages:
        role = message.get("role", "user")
        content = message.get("content", "")

        if content:
            formatted_history.append(f"{role.upper()}: {content}")

    if not formatted_history:
        return "No previous conversation."

    return "\n".join(formatted_history)


def build_search_query(question: str, previous_messages, max_previous_questions: int = 2):
    """
    Improve document retrieval for follow-up questions.
    Example: If user asks 'What careers can they prepare for?',
    the app also uses previous questions to understand what 'they' means.
    """
    previous_user_questions = [
        message.get("content", "")
        for message in previous_messages
        if message.get("role") == "user"
    ]

    previous_user_questions = previous_user_questions[-max_previous_questions:]

    if previous_user_questions:
        return "\n".join(previous_user_questions + [question])

    return question
def generate_answer(question: str, retrieved_results, chat_history: str = ""):
    documents = retrieved_results.get("documents", [[]])[0]
    metadatas = retrieved_results.get("metadatas", [[]])[0]

    if not documents:
        return "I could not find relevant information in the uploaded documents."

    context_parts = []

    for i, doc_text in enumerate(documents):
        metadata = metadatas[i]
        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "Unknown page")

        context_parts.append(
            f"Source: {source}, Page: {page}\n"
            f"Text:\n{doc_text}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
You are ResearchMate, an academic AI assistant using Retrieval-Augmented Generation.
You answer questions based on uploaded documents.

Important rules:
1. Use the conversation history only to understand follow-up questions, pronouns, and context.
2. Use ONLY the uploaded document context to provide factual answers.
3. If the answer is not found in the uploaded document context, say:
   "I could not find this information in the uploaded documents."
4. Do not invent information.
5. Give a clear beginner-friendly answer.
6. Mention the source file and page when possible.

Conversation history:
{chat_history}

Uploaded document context:
{context}

User question:
{question}

Answer:
"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            if response and response.text:
                return response.text

            return "The AI model returned an empty response. Please try again."

        except Exception as error:
            if attempt < 2:
                time.sleep(2)
            else:
                return (
                    "The AI service disconnected temporarily. "
                    "Please check your internet connection and try again.\n\n"
                    f"Technical detail: {type(error).__name__}"
                )
                
                

# =========================
# Chat History Storage
# =========================
CHAT_HISTORY_FILE = "chat_sessions.json"


def load_chat_sessions():
    """
    Load saved chat sessions from a JSON file.
    This makes the chat history appear again even after restarting the app.
    """
    if os.path.exists(CHAT_HISTORY_FILE):
        try:
            with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as file:
                data = json.load(file)
                if isinstance(data, dict):
                    return data
        except Exception:
            return {}

    return {}


def save_chat_sessions(chat_sessions):
    """
    Save all chat sessions to a JSON file.
    """
    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(chat_sessions, file, indent=4, ensure_ascii=False)


def create_new_chat():
    """
    Create a new empty chat.
    """
    chat_id = str(uuid.uuid4())

    st.session_state.chat_sessions[chat_id] = {
        "title": "New Chat",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": []
    }

    st.session_state.current_chat_id = chat_id
    save_chat_sessions(st.session_state.chat_sessions)


def make_chat_title(question):
    """
    Create a short chat title from the first user question.
    """
    title = question.strip().replace("\n", " ")

    if len(title) > 35:
        title = title[:35] + "..."

    return title


# =========================
# Initialize chat sessions
# =========================
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = load_chat_sessions()

if "current_chat_id" not in st.session_state:
    if len(st.session_state.chat_sessions) == 0:
        create_new_chat()
    else:
        first_chat_id = list(st.session_state.chat_sessions.keys())[0]
        st.session_state.current_chat_id = first_chat_id


# =========================
# Sidebar: Upload Documents
# =========================
st.sidebar.header("📄 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

build_button = st.sidebar.button("Build Knowledge Base")

if build_button:
    if not uploaded_files:
        st.sidebar.error("Please upload at least one PDF or TXT file.")
    else:
        with st.spinner("Reading and processing documents..."):
            raw_documents = load_uploaded_files(uploaded_files)

            if not raw_documents:
                st.error("No readable text was found in the uploaded documents.")
                st.stop()

            chunks = split_documents(raw_documents)
            total_chunks = store_chunks_in_chromadb(chunks)

            st.session_state["knowledge_base_ready"] = True
            st.sidebar.success(f"Knowledge base created with {total_chunks} chunks.")


# =========================
# Sidebar: Chat History
# =========================
st.sidebar.divider()
st.sidebar.header("💬 Chat History")

if st.sidebar.button("➕ New Chat"):
    create_new_chat()
    st.rerun()

current_chat_id = st.session_state.current_chat_id

# Show chat sessions in sidebar
for chat_id, chat_data in st.session_state.chat_sessions.items():
    title = chat_data.get("title", "New Chat")

    if chat_id == current_chat_id:
        button_label = f"✅ {title}"
    else:
        button_label = f"💬 {title}"

    if st.sidebar.button(button_label, key=f"chat_{chat_id}"):
        st.session_state.current_chat_id = chat_id
        st.rerun()

st.sidebar.divider()

if st.sidebar.button("🗑️ Delete Current Chat"):
    if current_chat_id in st.session_state.chat_sessions:
        del st.session_state.chat_sessions[current_chat_id]
        save_chat_sessions(st.session_state.chat_sessions)

    if len(st.session_state.chat_sessions) == 0:
        create_new_chat()
    else:
        st.session_state.current_chat_id = list(st.session_state.chat_sessions.keys())[0]

    st.rerun()

# =========================
# Sidebar: Download Current Chat
# =========================
st.sidebar.divider()
st.sidebar.header("⬇️ Export")

current_chat_id = st.session_state.current_chat_id
current_chat = st.session_state.chat_sessions[current_chat_id]

chat_text = f"Chat Title: {current_chat.get('title', 'New Chat')}\n"
chat_text += f"Created At: {current_chat.get('created_at', '')}\n\n"

for message in current_chat.get("messages", []):
    role = message.get("role", "unknown").upper()
    content = message.get("content", "")
    chat_text += f"{role}:\n{content}\n\n"

st.sidebar.download_button(
    label="Download Chat as TXT",
    data=chat_text,
    file_name="researchmate_chat_history.txt",
    mime="text/plain"
)

# =========================
# Main Chat Interface
# =========================
current_chat_id = st.session_state.current_chat_id
current_chat = st.session_state.chat_sessions[current_chat_id]

st.header(f"💬 {current_chat.get('title', 'New Chat')}")

st.caption(
    "Upload documents, build the knowledge base, then ask questions. "
    "Your chat history will be saved in the sidebar."
)

# Show old messages from current chat
for message in current_chat["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
question = st.chat_input("Ask a question based on your uploaded documents...")

if question:
    if not st.session_state.get("knowledge_base_ready", False):
        st.warning("Please upload documents and click 'Build Knowledge Base' first.")

    else:
        # Get previous messages before adding the new question
        previous_messages = current_chat["messages"].copy()

        # If this is the first user question, rename the chat title
        if current_chat["title"] == "New Chat":
            current_chat["title"] = make_chat_title(question)

        # Save and show user message
        user_message = {
            "role": "user",
            "content": question
        }

        current_chat["messages"].append(user_message)

        with st.chat_message("user"):
            st.write(question)

        # Generate assistant answer
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                search_query = build_search_query(question, previous_messages)
                chat_history = format_recent_chat_history(previous_messages)

                retrieved_results = retrieve_relevant_chunks(search_query)
                answer = generate_answer(question, retrieved_results, chat_history)

                st.write(answer)

                with st.expander("See retrieved document chunks"):
                    documents = retrieved_results.get("documents", [[]])[0]
                    metadatas = retrieved_results.get("metadatas", [[]])[0]

                    for i, doc_text in enumerate(documents):
                        metadata = metadatas[i]

                        st.markdown(
                            f"**Chunk {i + 1}** — "
                            f"{metadata.get('source')} page {metadata.get('page')}"
                        )

                        st.write(doc_text)
                        st.divider()

        # Save assistant answer
        assistant_message = {
            "role": "assistant",
            "content": answer
        }

        current_chat["messages"].append(assistant_message)

        # Save everything to file
        st.session_state.chat_sessions[current_chat_id] = current_chat
        save_chat_sessions(st.session_state.chat_sessions)

        st.rerun()