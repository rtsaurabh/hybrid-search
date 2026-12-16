import json
from collections import defaultdict


def load_queries(path):
    queries = {}
    with open(path, encoding="utf-8") as f:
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
    queries = load_queries("data/scifact/queries.jsonl")
    qrels = load_qrels("data/scifact/qrels/test.tsv")
    print(len(qrels), "test queries")

    for query_id in list(qrels)[:3]:
        print(queries[query_id], "->", qrels[query_id])
    
    fake = {"q1": [("A", 3), ("C", 2), ("D", 1)], "q2": [("F", 3), ("E", 2), ("G", 1)]}
print(recall_at_k(lambda q, k: fake[q][:k],
                  {"q1": "q1", "q2": "q2", "q3": "q3"},
                  {"q1": {"A", "B"}, "q2": {"E"}}, 3))