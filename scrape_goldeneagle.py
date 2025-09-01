import requests
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import WebBaseLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def scrape_goldeneagle():
    # URL of the website
    url = "https://goldeneagle.ai/"
    
    try:
        # Create a WebBaseLoader instance
        loader = WebBaseLoader(url)
        
        # Load the documents
        documents = loader.load()
        
        # Initialize text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Split documents into chunks
        chunks = text_splitter.split_documents(documents)
        
        # Initialize HuggingFace embeddings
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        embeddings = HuggingFaceEmbeddings(model_name=model_name)
        
        # Create vector store
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        # Save the vector store
        vectorstore.save_local("goldeneagle_data")
        
        print("Data has been successfully scraped and stored!")
        
        # Print some sample content
        print("\nSample content from the website:")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\nChunk {i+1}:")
            print(chunk.page_content[:200] + "...")
            
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    scrape_goldeneagle() 