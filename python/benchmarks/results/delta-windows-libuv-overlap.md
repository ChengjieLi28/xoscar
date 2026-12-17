# Collective benchmark comparison

- baseline: baseline-windows-libuv-overlap @ 08f5771831084e8b0ef8c4ac9ba21cc455082e8d (2026-12-17T15:27:03.709884+00:00)
- candidate: candidate-windows-libuv-overlap @ 492242f4174144d55b723c9e6286c712de782796 (2026-12-17T17:02:44.928585+00:00)
- status counts: {}

Delta = (candidate - baseline) / baseline × 100. Latency / bandwidth are P50 over the slowest rank per round. Rows with invalid baseline or candidate are excluded from deltas.

| Layer | Backend | Op | Ranks | Size | Base P50 ms | Cand P50 ms | ΔP50 % | Base P95 ms | Cand P95 ms | ΔBW % | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
