import heapq
import math
from collections import defaultdict
from index import tokenize, build_index,load_corpus


def search(query, index, doc_len, k=10, k1=1.5, b=0.75):
    scores = defaultdict(float)  
    N=len(doc_len)
    avgl=sum(doc_len.values())/N
    tokens=tokenize(query)
    # for word in tokens:
    #     try:
    #         index[word]
    #         nt=len(index[word])
    #         idf=math.log(1+(N-nt+0.5)/(nt+0.5))
    #         freq=index[word]
    #         for docs,ldoc in doc_len.items():
    #             scores[docs]+=idf*((freq*(k1+1))/(freq+k1*(1-b+b*ldoc/avgl)))
    #     except KeyError:
    #         pass
    for word in tokens:
        if word not in index:
            continue
        nt=len(index[word])
        idf=math.log(1+(N-nt+0.5)/(nt+0.5))
        for docs,freq in index[word]:
            ldoc=doc_len[docs]
            scores[docs]+=idf*((freq*(k1+1))/(freq+k1*(1-b+b*ldoc/avgl)))

    bst=heapq.nlargest(k,scores.items(),key= lambda x:x[1])
    return bst



# if __name__ == "__main__":
#     docs = {"a": "cell cell dna", "b": "cell", "c": "protein dna rna virus"}
#     index, doc_len = build_index(docs)
#     print(search("cell", index, doc_len))

if __name__ == "__main__":
    docs = load_corpus("data/scifact/corpus.jsonl")
    index, doc_len = build_index(docs)
    for doc_id, score in search("vitamin d infection risk", index, doc_len, k=5):
        print(round(score, 2), docs[doc_id][:90])