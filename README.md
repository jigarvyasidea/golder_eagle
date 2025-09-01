# Golden Eagle Website Scraper

This script scrapes data from the Golden Eagle website (https://goldeneagle.ai/) using LangChain and stores it in a vector database for further processing. It uses HuggingFace's sentence transformers for creating embeddings.

## Setup

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the script using:
```bash
python scrape_goldeneagle.py
```

The script will:
1. Scrape the content from the Golden Eagle website
2. Split the content into manageable chunks
3. Create embeddings using HuggingFace's sentence-transformers (all-MiniLM-L6-v2 model)
4. Store the data in a FAISS vector store
5. Save the vector store locally in the "goldeneagle_data" directory
6. Display sample content from the scraped data

## Output

The script will create a directory called `goldeneagle_data` containing the vector store of the scraped content. You can use this data for further processing or querying using LangChain.

## Note
The script uses the `sentence-transformers/all-MiniLM-L6-v2` model from HuggingFace, which is a lightweight and efficient model for creating embeddings. No API key is required as the model runs locally. 