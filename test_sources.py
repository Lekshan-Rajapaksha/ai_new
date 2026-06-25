import asyncio
from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from llama_index.llms.groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_collection("university_ai")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
index = VectorStoreIndex.from_vector_store(vector_store)

filters = MetadataFilters(filters=[
    ExactMatchFilter(key="degree", value="Computer Science"),
    ExactMatchFilter(key="year", value="2"),
    ExactMatchFilter(key="subject", value="Math")
])

async def test():
    chat_engine = index.as_chat_engine(
        chat_mode="context",
        filters=filters,
        similarity_top_k=2,
        streaming=True,
        llm=Groq(model="llama-3.1-8b-instant")
    )
    res = await chat_engine.astream_chat("What is the course about?")
    async for token in res.async_response_gen():
        pass
    print("Has source nodes:", hasattr(res, "source_nodes"))
    if hasattr(res, "source_nodes"):
        print(len(res.source_nodes))
        for n in res.source_nodes:
            print(n.metadata)

asyncio.run(test())
