import os

from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")

    loader = UnstructuredLoader(
        file_path="mediumblog1.txt", 
        chunking_strategy="basic", 
        max_characters=1000000 
        #1mil characters because we want to load entire file into one document   
    )
    document = loader.load() # load the entire file as a single langchain document

    print("splitting...")

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)# each chunk will be 1000 characters with no overlap (overlap used to maintain context between chunks)

    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))

    print("ingesting...")
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )# texts -> list of document chunks to be ingested into the Pinecone vector store
    # embeddings -> the vector embeddings for each document chunk, used by Pinecone for
    #  similarity search we just say here what model to use we do not pass the embeddings themselves
    # index_name -> the name of the Pinecone index where the vectors will be stored
    print("finish")
