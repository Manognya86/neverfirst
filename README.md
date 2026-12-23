# neverfirst

Finds vectors in a dot-product index that **no query can ever rank first**, and proves it.

If a search or recommendation system scores items by inner product, some items can be impossible to surface. It doesn't matter what the user types: another item always scores at least as high. Retrieval tests won't tell you this, because a test only covers the queries you tried. `neverfirst` covers all of them.

```python
import numpy as np
from neverfirst import best_rank

X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1], [0.1, 0.0]])
f = best_rank(X, 4)
f.dark            # True: item 4 can never be strictly first
f.certificates    # the items that always beat or tie it, with the weights that prove it
```

## How it works

If item *d* is a weighted average of other items, its score for any query is the same average of their scores. At least one of them must score as high as *d*. Those items and weights are a certificate you can check with one line of arithmetic.

- **Deeper ranks:** each extra certificate that uses none of the earlier items pushes the best possible rank down by one. Ten separate certificates prove the item never makes the top 10.
- **Witness queries:** if no certificate exists, the tool returns a query that does rank the item first, so either answer can be replayed.

The "first place" result is exact up to numerical tolerance, and the tests check it against a linear-programming solver. For deeper ranks the tool gives proven bounds: `rank_at_least` and `rank_at_most`.

## What it finds in real text

20,000 owner complaints from NHTSA, embedded with TF-IDF and SVD, with 200 random documents audited:

| Index | Never first | Never in the top 10 |
|---|---:|---:|
| Dot product, 8 dimensions | 85.5% | 62.5% |
| Dot product, 16 dimensions | 37.0% | 12.0% |
| Dot product, 32 dimensions | 0.5% | 0% |
| Dot product, 64 or 128 dimensions | 0% | 0% |
| Normalised, 128 dimensions | 0% | 0% |

Another 1% in every row share a vector with another document, so they can only tie. Those are reported as `duplicate`.

## When it matters

- **Worth checking:** recommenders with small item vectors (matrix factorisation often uses 8 to 64 dimensions) and vectors cut down to save space.
- **Not a problem:** cosine similarity or normalised vectors. Every distinct item can then be first for some query. If your index has dark items, normalising fixes it, though it also changes your rankings.
- **Not covered:** a reachable item can still be one that real users never reach. In the 32-dimension index almost nothing was dark, yet only 571 of the 20,000 documents came first for any of 2,000 real queries.

An audit took about 0.05 to 0.25 seconds per document here.

## Install and test

```bash
pip install -e .[test]
pytest
python benchmarks/complaints.py path/to/complaint/json
```

## Related work

The geometry is known. [Stolen Probability](https://arxiv.org/abs/2005.02433) showed it for words in language models, and [Recommendations and User Agency](https://arxiv.org/abs/1912.10068) studied which items recommender users can reach. I had not found a tool that audits a vector index this way as of December 2026, or one that uses separate certificates to bound the best rank. If you know one, please open an issue.

## Author

[Manognya Lokesh Reddy](https://github.com/Manognya86). Built with AI assistance (Claude Code). MIT license.
