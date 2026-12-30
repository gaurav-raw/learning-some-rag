from sentence_transformers import SentenceTransformer
import numpy as np
from search_utilis import CACHE_PATH, load_data

class SemanticSearch:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}
        self.embeddings_path = CACHE_PATH/"movie_embeddings.npy"
    
    def build_embeddings(self, documents : list[dict]):
        self.documents = documents
        for document in documents:
            self.document_map[document['id']] = document
        doc_strings = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.embeddings = self.model.encode(
            doc_strings,
            show_progress_bar=True
        )
        np.save(self.embeddings_path, self.embeddings)
        return self.embeddings

    def load_embeddings(self, documents : list[dict]):
        self.documents = documents
        for document in documents:
            self.document_map[document['id']] = document
        if self.embeddings_path.exists():
            self.embeddings = np.load(self.embeddings_path)
            assert len(self.embeddings) == len(documents), "Data lost while saving"
            return self.embeddings
        else: return self.build_embeddings(documents)

    def generate_embedding(self, text):
        if text == "":
            raise ValueError("Empty String")
        return self.model.encode([text])[0]

def verify_model():
    SemSearch = SemanticSearch()
    print(f"Model loaded: {SemSearch.model}")
    print(f"Max sequence length: {SemSearch.model.max_seq_length}")

def verify_embeddings():
    SemSearch = SemanticSearch()
    docs : list[dict] = load_data() 
    embeddings = SemSearch.load_embeddings(docs)
    print(f"Number of docs:   {len(docs)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )

def embed_text(text):
    sem = SemanticSearch()
    embedding = sem.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")
