import requests
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from transformers import pipeline

# --- 1. Setup ---
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
query = "Latest research on Alzheimer's treatments"

# --- 2. Fetch papers from Semantic Scholar ---
def fetch_papers(query, limit=5):
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,url,year,authors"
    }
    response = requests.get(SEMANTIC_SCHOLAR_API, params=params)
    data = response.json()
    return data.get("data", [])

papers = fetch_papers(query)

# --- 3. Init Chroma in-memory DB ---
client = chromadb.Client(Settings(anonymized_telemetry=False))
collection = client.create_collection(name="research_papers")

# --- 4. Load embedding model ---
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# --- 5. Store documents in Chroma ---
for i, paper in enumerate(papers):
    content = f"Title: {paper['title']}\nAbstract: {paper.get('abstract', '')}\nYear: {paper['year']}\nURL: {paper['url']}"
    embedding = embedder.encode(content).tolist()
    collection.add(
        ids=[str(i)],
        embeddings=[embedding],
        documents=[content],
        metadatas=[{"url": paper['url'], "title": paper['title']}]
    )

# --- 6. Retrieve top matches ---
query_embedding = embedder.encode(query).tolist()
results = collection.query(query_embeddings=[query_embedding], n_results=3)

# --- 7. Summarize with local model ---
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

summary_input = "\n\n".join(results['documents'])
summary = summarizer(summary_input, max_length=300, min_length=100, do_sample=False)

# --- 8. Output ---
print("\n=== Research Summary ===\n")
print(summary[0]['summary_text'])
print("\n=== Sources ===")
for meta in results['metadatas'][0]:
    print(f"- {meta['title']} ({meta['url']})")
