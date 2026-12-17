import time

import numpy as np
from sentence_transformers import SentenceTransformer

from bm25 import search
from cache import LRUCache
from embed import embed_search
from hybrid import hybrid_search
from index import build_index, load_corpus

docs = load_corpus("data/scifact/corpus.jsonl")
index, doc_len = build_index(docs)
cache = LRUCache(500)
model = SentenceTransformer("all-MiniLM-L6-v2")
M = np.load("data/emb.npy")
doc_ids=list(docs)

bm25 = lambda q, k: search(q, index, doc_len, k=k)
emb = lambda q, k: embed_search(q, model, doc_ids, M, k)
hyb = lambda q, k: hybrid_search(q, [bm25, emb], k)

def cached_search(query,k=10):

    alr=cache.get((query,k))
    if alr is not None:
        return alr
    ans=hyb(query,k)
    cache.put((query,k),ans)
    return ans

if __name__ == "__main__":
    while True:
        query = input("\nSearch (Enter to quit): ").strip()
        if not query:
            break

        start = time.perf_counter()
        results = cached_search(query)
        ms = (time.perf_counter() - start) * 1000
        for rank,(doc_id,score) in enumerate(results,start=1):
            print(rank , docs[doc_id][:90])

        print(f"{ms:.2f} ms")
    