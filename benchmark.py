import statistics
import time

from evaluate import load_qrels, load_queries
from main import cached_search

queries = load_queries("data/scifact/queries.jsonl")
qrels = load_qrels("data/scifact/qrels/test.tsv")


def median_ms():
    times = []
    for query_id in qrels:
        start = time.perf_counter()
        cached_search(queries[query_id])
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


cached_search("warm up")
print(f"first time: {median_ms():.2f} ms")
print(f"repeat:     {median_ms():.4f} ms")