# 🤖 RAG Chatbot – Document-based Q&A

## Introduction
This project develops an **AI chatbot using Retrieval-Augmented Generation (RAG)**, allowing users to ask questions and receive answers **based on PDF documents** provided to the system.

The chatbot helps **reduce hallucinations** or incorrect responses compared to traditional chatbots that rely solely on a language model.

---

## System Architecture
The system consists of the following components:

- **Embedding Model**: Sentence Transformers (`all-MiniLM-L6-v2`)  
- **Vector Database**: FAISS  
- **Local LLM**: Gemma 3 (1B parameters) running via Ollama  
- **Framework**: LangChain  
- **User Interface**: Streamlit  

---

## RAG Workflow
1. Load PDF documents into the system.  
2. Split text into smaller chunks and convert each into **vector embeddings**.  
3. Store embeddings in **FAISS** for semantic search.  
4. When a user asks a question:
   - Convert the question into an embedding  
   - Retrieve the most relevant document chunks  
   - Combine context and question to generate a detailed answer using the local LLM  

---

## Installation Guide

### 1️⃣ Install Python libraries
```bash
pip install -r requirements.txt

---
### 2️⃣ Install Ollama

Download Ollama from: https://ollama.com

Pull the model (for limited RAM, use the small model):
```ollama pull gemma3:1b

---

### 3️⃣ Load documents

Place your PDF file(s) in the data/ folder, then run:
```bash
 python ingest.py

---

### 4️⃣ Run the chatbot

Make sure Ollama is running, then launch:
```bash
streamlit run app.py

---

## Limitations

Due to RAM constraints, the system uses the small Gemma 3 (1B) model.

Answers may sometimes be short or incomplete, not fully covering the document.

Using a larger LLM (e.g., Llama 3, Gemma 9B) will significantly improve answer quality.

---

## Purpose

Demonstrate the RAG technique in practice

Research and experiment with document-based AI chatbots
