import numpy as np
from sentence_transformers import SentenceTransformer
import heapq
from index import load_corpus, build_index

# model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_corpus(docs, model):
    ltexts=[]
    doc_ids=[]
    for doc_id,text in docs.items():
        doc_ids.append(doc_id)
        ltexts.append(text)
    vecs=model.encode(ltexts,normalize_embeddings=True,show_progress_bar=True)
    return doc_ids,vecs


def embed_search(query,model,doc_ids,M,k=10):
    q=model.encode(query,normalize_embeddings=True)
    tscores=M@q
    scores=[]
    for i in range(len(doc_ids)):
        scores.append((doc_ids[i],tscores[i]))
    return heapq.nlargest(k,scores,key=lambda x:x[1])

if __name__ == "__main__":
    docs = load_corpus("data/scifact/corpus.jsonl")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_ids, M = embed_corpus(docs, model)
    np.save("data/emb.npy", M)
    print(M.shape)
    for doc_id, score in embed_search("heart attack", model, doc_ids, M, 5):
        print(round(float(score), 3), docs[doc_id][:90])

    