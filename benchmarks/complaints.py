"""How many documents are dark in a real text index?

Usage: python complaints.py DIR   (JSON files of NHTSA complaints, each a list with a "summary" field)
Embeds 20,000 complaints with TF-IDF + SVD, then audits a random 200 at several sizes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from neverfirst import best_rank


def run(X, docs, name):
    t = time.perf_counter()
    f = [best_rank(X, int(i), max_rank=10) for i in docs]
    took = (time.perf_counter() - t) / len(docs)
    q = np.random.default_rng(1).choice(len(X), 2000, replace=False)
    tops = set((X[q] @ X.T).argmax(1).tolist())
    return (f"{name:28s} never first {np.mean([x.dark and not x.duplicate for x in f]):6.1%}   duplicates {np.mean([x.duplicate for x in f]):5.1%}   never top 10 {np.mean([x.rank_at_least > 10 and not x.duplicate for x in f]):6.1%}"
            f"   {took:.2f} s/doc   {len(tops)} docs ever first over 2,000 real queries")


if __name__ == "__main__":
    texts = sorted({r["summary"] for p in sorted(Path(sys.argv[1]).glob("*.json")) for r in json.loads(p.read_text("utf-8")) if len(r["summary"]) > 100})
    rng = np.random.default_rng(0)
    texts = [texts[i] for i in rng.choice(len(texts), 20000, replace=False)]
    tfidf = TfidfVectorizer(max_features=20000, sublinear_tf=True, stop_words="english").fit_transform(texts)
    full = TruncatedSVD(128, random_state=0).fit_transform(tfidf)
    docs = rng.choice(len(texts), 200, replace=False)
    unit = full / np.linalg.norm(full, axis=1, keepdims=True)
    jobs = [(full[:, :d], docs, f"dot product, {d} dims") for d in (8, 16, 32, 64, 128)] + [(unit, docs, "normalised, 128 dims")]
    print("\n".join(Parallel(n_jobs=6)(delayed(run)(*j) for j in jobs)))
