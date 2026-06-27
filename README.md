# ResearchMate: AI Document Assistant using Retrieval-Augmented Generation

## Overview

**ResearchMate** is an AI-powered document assistant that allows users to upload academic PDF or TXT documents and ask questions based on the uploaded content. The system uses **Retrieval-Augmented Generation (RAG)** to search relevant parts of the document before generating an answer, helping users receive responses that are grounded in the uploaded source material.

This project was developed as part of my growing interest in **Artificial Intelligence, educational technology, and research-based software development**. As a student of **Informatics and Computer Engineering Education**, I wanted to build a practical AI tool that can support students, researchers, and lecturers in understanding academic documents more efficiently.

## Motivation

Many students and researchers spend a lot of time reading long academic papers, reports, and lecture materials. Sometimes, it is difficult to quickly identify the main ideas, methodology, results, or conclusion of a document.

ResearchMate was created to help solve this problem by allowing users to upload a document and interact with it through a chatbot interface. Instead of simply reading the entire file manually, users can ask questions such as:

* What is this document about?
* Summarize this paper in simple terms.
* What methodology is used?
* What are the main points?
* What is the conclusion?
* Translate or explain this document in another language.

The goal is not to replace reading or critical thinking, but to support faster understanding and more effective learning.

## Key Features

* Upload PDF or TXT documents
* Extract text from uploaded documents
* Split documents into smaller text chunks
* Store document chunks in a vector database
* Retrieve relevant chunks based on user questions
* Generate answers using an AI language model
* Provide source-based answers with document references
* Support follow-up questions using recent chat history
* Save chat sessions in a sidebar
* Create new chats
* Delete current chat sessions
* Download chat history as a TXT file
* Prevent unsupported answers by telling the user when information is not found in the uploaded document

## Technologies Used

| Technology               | Purpose                                      |
| ------------------------ | ----------------------------------------- |
| Python                   | Main programming language                    |
| Streamlit                | Web application interface                    |
| ChromaDB                 | Vector database for document retrieval       |
| Google Gemini API        | AI response generation                       |
| LangChain Text Splitters | Splitting long documents into smaller chunks |
| PyPDF                    | Extracting text from PDF files               |
| Python-dotenv            | Managing environment variables securely      |
| JSON                     | Saving chat history locally                  |

## How the System Works

The system follows a Retrieval-Augmented Generation workflow:

1. The user uploads a PDF or TXT document.
2. The app extracts the text from the document.
3. The text is split into smaller chunks.
4. The chunks are stored inside ChromaDB.
5. When the user asks a question, the app searches for the most relevant chunks.
6. The relevant document context is sent to the Gemini AI model.
7. The chatbot generates an answer based only on the retrieved document content.
8. The answer is displayed together with source information.

## Project Structure

```text
researchmate-rag-chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env
├── chroma_db/
├── chat_sessions.json
└── venv/
```

Important note: `.env`, `venv/`, `chroma_db/`, and `chat_sessions.json` should not be uploaded to GitHub because they may contain private keys, local files, or generated data.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/researchmate-rag-chatbot.git
cd researchmate-rag-chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows PowerShell:

```bash
venv\Scripts\activate
```

### 4. Install Required Packages

```bash
pip install -r requirements.txt
```

### 5. Create a `.env` File

Create a file named `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```
## Screenshots

### Home and Document Upload

![Home and Upload](screenshots/01_home_upload.png)

### Document-Based Question Answering

![Document Answer](screenshots/02_document_answer.png)

### Chat History and Export Feature

![Chat History and Export](screenshots/03_chat_history_export.png)

## Example Use Cases

ResearchMate can be used for:

* Summarizing academic papers
* Understanding lecture notes
* Asking questions about research reports
* Extracting methodology from a paper
* Explaining difficult academic content in simple terms
* Translating or paraphrasing document content
* Supporting students during study and research preparation



## What I Learned

Through this project, I learned how to:

* Build an AI web application using Streamlit
* Work with PDF and TXT document processing
* Use a vector database for semantic retrieval
* Apply Retrieval-Augmented Generation in a practical project
* Integrate an AI language model into a real application
* Manage chat history and user sessions
* Improve answer reliability by grounding responses in uploaded documents
* Create a project that connects Artificial Intelligence with education and research support

## Relevance to AI and Research

This project reflects my interest in using Artificial Intelligence to solve practical learning and research problems. It combines several important AI concepts, including natural language processing, semantic search, vector databases, and large language model integration.

I am especially interested in how AI can support education, research productivity, and intelligent learning systems. ResearchMate is a starting point for exploring how AI assistants can help students and researchers interact with academic documents more effectively.

## Future Improvements

Planned improvements include:

* Adding support for DOCX files
* Improving document citation accuracy
* Adding user authentication
* Supporting multiple document collections
* Adding multilingual interface options
* Deploying the app online
* Adding evaluation metrics for retrieval accuracy
* Improving the design of the user interface

## Author

**Jamilu Ishiyaku Abdulrahman**
Informatics and Computer Engineering Education
Universitas Negeri Semarang, Indonesia

## License

This project is for educational and research portfolio purposes.
