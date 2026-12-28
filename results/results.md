# Default vs square anchors

| Anchors | Anchors/position | Params | mAP (11-pt) | mAP (area) | Final loss | RPN box loss | Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 3 | 41,396,536 | 74.94% | 77.22% | 0.1857 | 0.0055 | 24.4 |
| square | 1 | 41,393,966 | 74.07% | 76.30% | 0.1474 | 0.0138 | 25.6 |

Losses are averages over the last epoch. Time is training only, without evaluation.

## Largest per-class differences

AP in % (11-point); difference = default − square, in points.

| Better anchors | Class | default AP | square AP | Difference |
|---|---|---:|---:|---:|
| default | sofa | 70.1 | 65.3 | +4.7 |
| default | cow | 81.4 | 77.0 | +4.4 |
| default | horse | 83.7 | 80.8 | +2.9 |
| default | tvmonitor | 75.8 | 73.2 | +2.6 |
| default | aeroplane | 81.3 | 79.2 | +2.1 |
| square | bicycle | 81.6 | 83.4 | -1.8 |
| square | sheep | 72.9 | 73.8 | -0.9 |
| square | car | 85.0 | 85.7 | -0.7 |
| square | bottle | 63.3 | 63.9 | -0.6 |
| square | boat | 60.8 | 61.2 | -0.5 |
