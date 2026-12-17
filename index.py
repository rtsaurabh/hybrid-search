import json
import re
from collections import Counter, defaultdict


def load_corpus(path):
    docs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs[d["_id"]] = d["title"] + " " + d["text"]
    return docs


def tokenize(text):
    text1=text.lower()
    tokens=re.findall(r"[a-z0-9]+",text1)
    return tokens


def build_index(docs):
    index = defaultdict(list) 
    doc_len = {}                
    for doc_id, text in docs.items():
        tokens=tokenize(text=text)
        doc_len[doc_id]=len(tokens)
        count=Counter(tokens)
        for key,value in count.items():
            index[key].append((doc_id,value))
    return index, doc_len


if __name__ == "__main__":
    print(tokenize("Vitamin D reduces COVID-19 risk!"))
    docs = load_corpus("data/scifact/corpus.jsonl")
    index, doc_len = build_index(docs)
    print(len(docs), "docs,", len(index), "unique words")
    print(index["vitamin"][:5])

    