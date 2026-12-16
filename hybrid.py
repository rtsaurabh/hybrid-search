
from collections import defaultdict
import heapq

def hybrid_search(query,search_fns,k=10,depth=100):
    scores=defaultdict(float)
    
    for fns in search_fns:
        ans=fns(query,depth)
        r=1
        for doc_id,score in ans:
            scores[doc_id]+=1/(60+r)
            r+=1
    return heapq.nlargest(k,scores.items(),key=lambda x:x[1])
