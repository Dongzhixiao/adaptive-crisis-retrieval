# Adaptive crisis retrieval

Retrieve five items per query from a labeled vector index using class probabilities and cosine similarity.

Install with `python -m pip install numpy scipy`.

```python
import numpy as np
from retrieval import candidates, fit, retrieve

rng = np.random.default_rng(17)
x = rng.normal(size=(80, 16))
x /= np.linalg.norm(x, axis=1, keepdims=True)
labels = np.arange(60) % 4
prob = rng.dirichlet(np.ones(4), size=20)
primary = prob.argmax(axis=1)
cosine, ids, nearest = candidates(x[60:], x[:60], labels, 4)
truth = np.arange(15) % 4
model = fit(prob[:15], cosine[:15], primary[:15], truth, nearest[:15])
print(retrieve(model, prob[15:], cosine[15:], primary[15:], ids[15:]))
```

Use unit vectors, positive class probabilities and zero-based labels. Each class needs at least five indexed items. Fit on a separate calibration set. Primary labels can be supplied independently of the probability ranking. Results are row indices into the index.
