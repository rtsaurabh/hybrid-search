import numpy as np

def kmeans(M,n_clusters=70,iters=20,seed=0):
    rng=np.random.default_rng(seed)
    start=rng.choice(len(M),n_clusters,replace=False)
    C=M[start].copy()

    for _ in range(iters):
        assign = np.argmax(M@C.T,axis=1)
        for j in range(n_clusters):
            members=M[assign==j]
            if len(members)==0:
                continue
            total=members.sum(axis=0)
            C[j]=total/np.linalg.norm(total)
    assign=np.argmax(M@C.T, axis=1)
    return C,assign

def ivf_search(q,M,C,clusters,nprobe,k=10):
    closest=np.argsort(-(C@q))[:nprobe]
    rows=np.concatenate([clusters[j] for j in closest])
    scores=M[rows]@q
    best=np.argsort(-scores)[:k]
    return rows[best],len(rows)

if __name__=="__main__":
    from sentence_transformers import SentenceTransformer
    from evaluate import load_qrels,load_queries

    M=np.load("data/emb.npy")
    C,assign=kmeans(M)
    clusters=[np.where(assign==j)[0] for j in range(len(C))]

    queries=load_queries("data/scifact/queries.jsonl")
    qrels=load_qrels("data/scifact/qrels/test.tsv")
    model=SentenceTransformer("all-MiniLM-L6-v2")
    Q=model.encode([queries[i] for i in qrels],normalize_embeddings=True)

    print("nprobe scanned kept")
    for nprobe in (1,2,4,8,16,70):
        kept=0
        scanned=0
        for q in Q:
            exact=set(np.argsort(-(M@q))[:10])
            found,n=ivf_search(q,M,C,clusters,nprobe)
            kept+=len(exact&set(found))/10
            scanned+=n/len(M)
        print(nprobe,round(100*scanned/len(Q),1),round(100*kept/len(Q),1))
