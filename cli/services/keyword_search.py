import os
import pickle
import math
from .search_utilis import (
    Movie,
    load_data,
    load_stopwords,
    CACHE_PATH
)

import string
from nltk.stem import PorterStemmer
from collections import defaultdict, Counter

stopwords = load_stopwords()
stemmer = PorterStemmer()

class InvertedIndex:
    def __init__(self) -> None:
        self.index = defaultdict(set)
        self.docmap: dict[int, Movie] = {} # maps movie id to movie object
        self.index_path = CACHE_PATH/"inverted_index.pkl"
        self.docmap_path = CACHE_PATH/"docmap.pkl"
        self.term_frequency_path = CACHE_PATH/"term_frequency_path.pkl"
        self.term_frequency = defaultdict(Counter)


    def build(self) -> None:
        movies = load_data()
        for m in movies:
            doc_id = m["id"]
            doc_description = f"{m['title']} {m['description']}"
            self.docmap[doc_id] = m
            self.__add_document(doc_id, doc_description)

    def save(self) -> None:
        os.makedirs(CACHE_PATH, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)
        with(open(self.term_frequency_path, "wb")) as f:
            pickle.dump(self.term_frequency, f)

    def get_documents(self, term: str) -> list[int]:
        doc_ids = self.index.get(term, set())
        return sorted(doc_ids)

    def get_bm25_idf(self, term: str):
        N = len(self.docmap) # total_doc_count
        df = len(self.index[term]) #doc frequency
        BM_IDF = math.log((N - df + 0.5) / (df + 0.5) + 1)
        return BM_IDF

    def get_idf(self, term):
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index[term])
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))

    def get_tf(self, doc_id, term):
        term = clean_text(term)
        if len(term) != 1:
            raise ValueError("CAN ONLY HAVE ONE TOKENS")
        return self.term_frequency[doc_id][term[0]]

    def __add_document(self, doc_id: int, text: str) -> None:
        tokens = clean_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        return self.term_frequency[doc_id].update(tokens)

    def load(self):
        try:
            with open(self.index_path, "rb") as f:
                self.index = pickle.load(f)
            with open(self.docmap_path, "rb") as f:
                self.docmap = pickle.load(f)
            with open(self.term_frequency_path, "rb") as f:
                self.term_frequency = pickle.load(f)
        except FileNotFoundError:
            print("Inverted index or docmap not found. Please build the index first.")

def idf_command(term) -> float:
    token = clean_text(term)
    if len(token) != 1:
        raise ValueError("Incorrect amount of values filled")
    idx = InvertedIndex()
    idx.load()
    return idx.get_idf(token[0])

def bm25idf_command(term) -> float:
    token = clean_text(term)
    if len(token) != 1:
        raise ValueError("Incorrect amount of values filled")
    idx = InvertedIndex()
    idx.load()
    return idx.get_bm25_idf(token[0])

def build_command() -> None:
    idx = InvertedIndex()
    idx.build()
    idx.save()

def tf_command(doc_id, term) -> int:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, term)

def clean_text(text) -> list[str]: # returns tokens
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text_tokens = [stemmer.stem(t) for t in text.split() if t not in stopwords]
    return text_tokens
    
def tokens_match(query, movie):
    qtokens = clean_text(query)
    mtokens = clean_text(movie)
    for q in qtokens:
        if q in mtokens:
            return True
    return False

def search_command(query, num = 5):
    idx = InvertedIndex()
    idx.load()
    doc_ids = set()
    documents = []
    for term in clean_text(query):
        matching_doc_ids = idx.get_documents(term)
        for id in matching_doc_ids:
            if id in doc_ids:
                continue
            doc_ids.add(id)
            documents.append(idx.docmap[id])
            if len(doc_ids) >= num:
                break
        if len(doc_ids) >= num:
                break

    return documents