# Collective benchmark comparison

- baseline: baseline-windows-libuv-256MiB @ 08f5771831084e8b0ef8c4ac9ba21cc455082e8d (2026-12-17T15:24:56.816124+00:00)
- candidate: candidate-windows-libuv-256MiB @ 492242f4174144d55b723c9e6286c712de782796 (2026-12-17T17:00:47.810615+00:00)
- status counts: {'improvement': 7, 'same': 7, 'regression': 1}

Delta = (candidate - baseline) / baseline × 100. Latency / bandwidth are P50 over the slowest rank per round. Rows with invalid baseline or candidate are excluded from deltas.

| Layer | Backend | Op | Ranks | Size | Base P50 ms | Cand P50 ms | ΔP50 % | Base P95 ms | Cand P95 ms | ΔBW % | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| api | gloo | allgather | 2 | 256 MiB | 379.06 | 312.14 | -17.6% | 391.34 | 322.69 | +21.4% | improvement |
| api | gloo | allreduce | 2 | 256 MiB | 2105.6 | 2056.0 | -2.4% | 2127.3 | 2337.6 | +2.4% | same |
| api | gloo | alltoall | 2 | 256 MiB | 188.93 | 183.89 | -2.7% | 192.94 | 187.08 | +2.7% | same |
| api | gloo | broadcast | 2 | 256 MiB | 299.59 | 152.62 | -49.1% | 308.82 | 155.42 | +96.3% | improvement |
| api | gloo | reduce | 2 | 256 MiB | 2028.1 | 2109.8 | +4.0% | 2203.5 | 2350.5 | -3.9% | same |
| native | gloo | allgather | 2 | 256 MiB | 407.06 | 311.39 | -23.5% | 434.64 | 316.49 | +30.7% | improvement |
| native | gloo | allreduce | 2 | 256 MiB | 2110.1 | 2034.9 | -3.6% | 2204.7 | 2260.7 | +3.7% | same |
| native | gloo | alltoall | 2 | 256 MiB | 190.91 | 157.47 | -17.5% | 214.33 | 171.33 | +21.2% | improvement |
| native | gloo | broadcast | 2 | 256 MiB | 184.57 | 150.71 | -18.4% | 195.06 | 152.10 | +22.5% | improvement |
| native | gloo | reduce | 2 | 256 MiB | 2124.8 | 2194.8 | +3.3% | 2172.8 | 2359.5 | -3.2% | same |
| pg | gloo | allgather | 2 | 256 MiB | 319.38 | 325.89 | +2.0% | 333.32 | 326.93 | -2.0% | same |
| pg | gloo | allreduce | 2 | 256 MiB | 2077.6 | 2076.2 | -0.1% | 2149.2 | 2156.4 | +0.1% | same |
| pg | gloo | alltoall | 2 | 256 MiB | 201.95 | 156.83 | -22.3% | 211.58 | 171.45 | +28.8% | improvement |
| pg | gloo | broadcast | 2 | 256 MiB | 187.60 | 141.37 | -24.6% | 190.05 | 153.55 | +32.7% | improvement |
| pg | gloo | reduce | 2 | 256 MiB | 1889.7 | 2145.0 | +13.5% | 2121.8 | 2171.1 | -11.9% | regression |
