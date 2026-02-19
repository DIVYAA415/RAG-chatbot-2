import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
st.set_page_config(page_title="c++ rag chatbot 2", layout="wide"   )
st.title("c++ rag chatbot  ")

load_dotenv()
@st.cache_resource
def load_vectorstore():
    loader = TextLoader("c++.txt", encoding="utf-8")
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    final_docs=text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.from_documents(final_docs, embeddings)
    return db
db=load_vectorstore()
llm=Ollama(model="gemma2:2b")
user_question=st.text_input("ask the question about c++")
if user_question:
    with st.spinner("thinking....."):
        docs=db.similarity_search(user_question,k=3)
        context="\n".join([doc.page_content for doc in docs])

        prompt=f""" answer the question using only the context below.
        context: 
        {context}

        Question: {user_question}
        Answer:""" 
        response=llm.invoke(prompt)
        st.subheader("Answer: ") 
        st.write(response) 

