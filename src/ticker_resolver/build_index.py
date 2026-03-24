#Script that creats an index vector of enterprises
#This script reads the enterprises -> creates the embeddings vector -> saves the
#embeddings on a vectorial base.

from chromadb.config import Settings
import chromadb
import ollama
import pandas as pd

df = pd.read_csv("data/companies.csv")
df.columns = df.columns.str.lower()

client = chromadb.Client(
    Settings(persist_directory="./vector_db")
)

collection = client.get_or_create_collection("companies")

for _, row in df.iterrows():

    text = f"{row['name']} {row['ticker']} {row['sector']}"

    embedding = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )["embedding"]

    collection.add(
        ids=[row["ticker"]],
        embeddings=[embedding],
        documents=[row["name"]],
        metadatas=[{"ticker": row["ticker"]}]
    )

print("Index persisted.")

#Each embedding contains Apple Inc AAPL Technology
#The more info each embedding has, the better the accuracy.
