CG from each initialisation until the best lower bound is within the threshold of the reference (time includes initialisation; mean over test instances).

| method | 0.1%: time / iters / solved | 0.05%: time / iters / solved | 0.025%: time / iters / solved |
|---|---:|---:|---:|
| coldstart | 0.4 / 41.3 / 100 | 0.4 / 41.4 / 100 | 0.4 / 41.5 / 100 |
| LPR (dual lower bound) | 1.0 / 47.6 / 100 | 1.0 / 47.8 / 100 | 1.0 / 47.8 / 100 |
| initial RMP, homogeneous patterns | 0.4 / 39.9 / 100 | 0.4 / 39.9 / 100 | 0.4 / 40.0 / 100 |
| column pre-population | 0.2 / 2.6 / 100 | 0.2 / 2.6 / 100 | 0.2 / 2.7 / 100 |
| nearest neighbour | 0.1 / 6.0 / 100 | 0.1 / 6.4 / 100 | 0.1 / 6.4 / 100 |
| random forest | 0.2 / 22.6 / 100 | 0.2 / 26.1 / 100 | 0.3 / 27.6 / 100 |
| network (single-sampling) | 0.4 / 40.7 / 100 | 0.4 / 40.7 / 100 | 0.4 / 40.8 / 100 |
| network (double-sampling) | 0.4 / 40.9 / 100 | 0.4 / 40.9 / 100 | 0.4 / 41.0 / 100 |
