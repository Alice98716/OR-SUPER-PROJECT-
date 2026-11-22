CG from each initialisation until the best lower bound is within the threshold of the reference (time includes initialisation; mean over test instances).

| method | 0.1%: time / iters / solved | 0.05%: time / iters / solved | 0.025%: time / iters / solved |
|---|---:|---:|---:|
| coldstart | 223.4 / 27.2 / 39 | 241.4 / 29.6 / 31 | 257.9 / 31.9 / 24 |
| LPR (dual lower bound) | 33.6 / 4.2 / 40 | 47.4 / 6.0 / 40 | 65.2 / 8.1 / 40 |
| column pre-population | 11.5 / 1.2 / 40 | 13.2 / 1.4 / 40 | 18.3 / 2.1 / 40 |
| nearest neighbour | 29.4 / 3.9 / 40 | 56.9 / 7.3 / 40 | 80.5 / 10.1 / 40 |
| random forest | 27.2 / 3.7 / 40 | 50.1 / 6.7 / 40 | 74.3 / 9.6 / 40 |
| network (single-sampling) | 52.4 / 6.6 / 40 | 71.8 / 8.7 / 40 | 96.4 / 11.3 / 40 |
| network (double-sampling) | 28.7 / 3.9 / 40 | 56.8 / 7.4 / 40 | 81.4 / 10.3 / 40 |
