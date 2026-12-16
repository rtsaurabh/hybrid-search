import json
from collections import defaultdict
from index import load_corpus, build_index
from bm25 import search
from sentence_transformers import SentenceTransformer
from embed import embed_search
import numpy as np
from hybrid import hybrid_search


def load_queries(path):
    queries = {}
    with open(path,encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    return queries


def load_qrels(path):
    qrels = defaultdict(set)      # query_id -> set of correct paper ids
    with open(path, encoding="utf-8") as f:
        next(f)                  
        for line in f:
            query_id, doc_id, score = line.strip().split("\t")
            score=int(score)
            if (score>0):
                qrels[query_id].add(doc_id)
    return qrels

def recall_at_k(search_fn,queries,qrels,k=10):
    correct=0
    # for query_id,text in queries.items():
    #     out=search_fn(text,k)
    #     set1=set(out.keys())
    #     set2=qrels[query_id]
    #     set3=set1.intersection(set2)
    #     correct+=len(set3)/len(set2)

    for query_id,cset in qrels.items():
        out=search_fn(queries[query_id],k)
        oset=set()
        for doc_id,score in out:
            oset.add(doc_id)
        correct+=len(cset.intersection(oset))/len(cset)


    return correct/len(qrels)


if __name__ == "__main__":
    docs = load_corpus("data/scifact/corpus.jsonl")
    index, doc_len = build_index(docs)
    queries = load_queries("data/scifact/queries.jsonl")
    qrels = load_qrels("data/scifact/qrels/test.tsv")

    bm25 = lambda q, k: search(q,index,doc_len,k=k)
    for k in (1, 10, 100):
        print(k, recall_at_k(bm25,queries,qrels,k))

    model = SentenceTransformer("all-MiniLM-L6-v2")
    M = np.load("data/emb.npy")
    doc_ids = list(docs)
    emb = lambda q, k: embed_search(q, model, doc_ids, M, k)
    print("Embeddings recall@10:", recall_at_k(emb, queries, qrels, 10))

    hyb = lambda q, k: hybrid_search(q, [bm25, emb], k)
    print("Hybrid recall@10:", recall_at_k(hyb, queries, qrels, 10))

    train = load_qrels("data/scifact/qrels/train.tsv")
    for depth in (10, 20, 50, 100):
        h = lambda q, k: hybrid_search(q, [bm25, emb], k, depth)
        print("train, depth", depth, recall_at_k(h, queries, train, 10))