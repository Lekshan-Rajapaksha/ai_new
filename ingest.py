# ingest.py (Corrected Version for latest llama-index)
import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
# This is the corrected import path
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.node_parser import SimpleNodeParser
# This is the corrected import path
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import os

print("Starting data ingestion...")

# --- 1. Load Documents ---
# --- 1. Load Documents ---
documents = []
if not os.path.exists('./data'):
    print("Error: 'data' directory not found. Please create it and add your documents.")
    exit()

for degree in os.listdir('./data'):
    degree_path = os.path.join('./data', degree)
    if os.path.isdir(degree_path):
        for year in os.listdir(degree_path):
            year_path = os.path.join(degree_path, year)
            if os.path.isdir(year_path):
                # ADDED: Loop through the new 'subject' directory
                for subject in os.listdir(year_path):
                    subject_path = os.path.join(year_path, subject)
                    if os.path.isdir(subject_path):
                        print(f"Loading documents from: {subject_path}")
                        # Point the reader to the new, deeper subject_path
                        reader = SimpleDirectoryReader(input_dir=subject_path, required_exts=[".pdf"])
                        docs_for_subject = reader.load_data()
                        for doc in docs_for_subject:
                            # UPDATED: Add the 'subject' to the metadata without wiping existing metadata (file_name, page_label)
                            doc.metadata.update({
                                "degree": degree, 
                                "year": year.replace('Year_', ''), 
                                "subject": subject
                            })
                        documents.extend(docs_for_subject)

if not documents:
    print("No documents found. Please check your data folder structure.")
    exit()

print(f"Loaded {len(documents)} documents.")

print(f"Loaded {len(documents)} documents.")

# --- 2. Initialize Embedding Model ---
print("Initializing embedding model...")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# --- 3. Chunking (Node Parsing) ---
print("Chunking documents into nodes...")
parser = SimpleNodeParser.from_defaults(chunk_size=1024, chunk_overlap=20)
nodes = parser.get_nodes_from_documents(documents)
print(f"Created {len(nodes)} nodes.")

# --- 4. Setup Vector Store (ChromaDB) ---
print("Setting up ChromaDB vector store...")
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("university_ai")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# --- 5. Create and Persist Index ---
print("Creating and persisting index... This may take a few minutes.")
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True,
)

print("\n-----------------------------------------------------")
print("✅ Ingestion complete.")
print(f"✅ Vector store created at './chroma_db'")
print("-----------------------------------------------------")