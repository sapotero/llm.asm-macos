import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model, _ = load(sys.argv[1])
for path in sys.argv[2:]:
    stem = path.removesuffix(".ids")
    ids = [int(v) for v in open(path).read().split(",")]
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)[0, -1].astype(mx.float32)
    np.array(logits).tofile(stem + ".logits")
    out = []
    for _ in range(32):
        tok = mx.argmax(logits).item()
        out.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[0, -1].astype(mx.float32)
    open(stem + ".greedy", "w").write(",".join(map(str, out)) + "\n")
    print(stem, len(ids), out[:8])
