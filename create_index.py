import os

from dotenv import load_dotenv
from pinecone import (
    Pinecone,
    ServerlessSpec,
)  # Import Pinecone client and ServerlessSpec for creating serverless indexes and this is where the user specifies the cloud and region for the index.

load_dotenv()

if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index_name = os.environ["INDEX_NAME"]

    if pc.has_index(index_name):
        print(f"Index '{index_name}' found, deleting...")
        pc.delete_index(index_name)

    # Create the Pinecone index with the specified configuration.(this is a serverless database that automatically scales based on usage)
    pc.create_index(
        name=index_name,
        vector_type="dense",  # this is a semantic vector type, meaning the vectors are dense and represent semantic meaning of the data. not just positional information.
        dimension=1536,  # OpenAIEmbeddings default (text-embedding-3-small) the index dimension must match the embedding dimension.
        metric="cosine",  # metric is how pinecone calculates similarity between vectors. cosine similarity is commonly used for semantic search.    (other options include "euclidean" and "dotproduct")
        spec=ServerlessSpec(
            cloud="aws", region="us-east-1"
        ),  # specify the cloud and region for the serverless index.
    )
    print(f"Index '{index_name}' created")
