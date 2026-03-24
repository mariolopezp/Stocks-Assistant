from chromadb.config import Settings
import chromadb
import ollama

client = chromadb.Client(
    Settings(persist_directory="./vector_db")
)

collection = client.get_collection("companies")

def resolve_ticker(query):

    embedding = ollama.embeddings(
        model="nomic-embed-text",
        prompt=query
    )["embedding"]

    results = collection.query(
        query_embeddings=[embedding],
        n_results=1
    )

    ticker = results["metadatas"][0][0]["ticker"]
    name = results["documents"][0][0]

    return ticker, name