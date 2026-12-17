# Hybrid Search Engine

A search engine for scientific papers. Type a query and it returns the 10 most relevant abstracts out of 5,183, by combining keyword search (BM25) with meaning-based search (embeddings).

## Results

Recall@10 is the share of correct papers that appear in the top 10, averaged over the 300 test queries of the SciFact dataset.

| Method | Recall@10 |
|---|---|
| BM25 | 0.782 |
| Embeddings | 0.783 |
| **Hybrid** | **0.839** |

Median search time is 16 ms on a MacBook Air (M4). Repeated searches come from the cache and take under 0.01 ms.

## How it works

1. **BM25** scores papers by the query words they contain. An inverted index means only papers containing those words are checked.
2. **Embeddings** turn the query and every paper into vectors (`all-MiniLM-L6-v2`) and compare them by cosine similarity.
3. **Hybrid** merges the two rankings with Reciprocal Rank Fusion, which uses each paper's rank instead of its raw score.
4. **An LRU cache** stores recent searches, using a dictionary and a doubly linked list.

## What I found: a smaller depth works better

Depth is how many papers are taken from each search before merging. Depth 10 gave a recall of 0.839, while depth 100 gave 0.821.

With depth 100, a paper with an average rank in both lists can beat a paper ranked at the top of only one list. With depth 10, those average papers never enter the merge. I chose the depth on the separate training queries, where 10 also scored best, and then measured it on the test queries.

## Experiment: searching without checking every paper (IVF)

Embedding search compares the query with all 5,183 papers. IVF groups the papers into 70 clusters with k-means and searches only the clusters closest to the query.

| Clusters opened | Papers checked | Exact top 10 found |
|---|---|---|
| 1 | 1.7% | 51.5% |
| 2 | 3.4% | 65.6% |
| 4 | 6.6% | 78.5% |
| 8 | 12.8% | 88.5% |
| 16 | 25.5% | 95.7% |
| 70 | 100% | 100% |

Opening 16 clusters checks about a quarter of the papers and still finds 95.7% of the exact top 10. This is a separate experiment and is not used in `main.py`.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy sentence-transformers

mkdir -p data && cd data
curl -LO https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip scifact.zip && cd ..

python embed.py       # run once: creates and saves the paper vectors
python main.py        # search
python evaluate.py    # recall numbers
python benchmark.py   # search times
python ivf.py         # IVF table
```

## Files

| File | What it does |
|---|---|
| `index.py` | Loads the papers and builds the inverted index |
| `bm25.py` | BM25 search |
| `embed.py` | Embedding search |
| `hybrid.py` | Merges the two rankings |
| `cache.py` | LRU cache |
| `main.py` | Interactive search |
| `evaluate.py` | Recall@k |
| `benchmark.py` | Search times |
| `ivf.py` | IVF experiment |

## Note

Built with AI guidance. The IVF module was largely AI-written, and I plan to reimplement it myself.
