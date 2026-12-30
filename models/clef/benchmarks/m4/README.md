# Clef: new questions about a cached text

Mac mini M4 · 16 GiB · macOS 26.5.2 · December 30, 2026 · Clef 0.2.0 · Metal · 4-bit MLX weights

| Text | Reused | Cache cleared | Text cached | Time saved |
|---|---:|---:|---:|---:|
| Short, 327 tokens | 50 tokens | 1,375 ms | 1,194 ms | 13% |
| Long, 951 tokens | 674 tokens | 3,997 ms | 1,217 ms | 70% |

Medians of six pairs. The cached times are almost equal because both leave exactly 277 tokens to process.

## Method

The script starts a release build on a temporary local port. Each text gets one warm-up and six pairs. Both sides of a pair send the same three questions, and the order alternates.

1. **Cache cleared.** Clear the cache, then send the request.
2. **Text cached.** Clear the cache, ask whether the light is on, then send the request with the same `state`.

Only `usage.latency_ms` of the final request counts. It includes JSON parsing, tokenization and inference, and excludes server startup, queueing, HTTP transfer and the first question. The script checks the number of reused tokens, confirms zero output tokens and compares the full answers. The long text repeats a sentence about furniture 78 times. There are no images.

The run recorded commit `0268d5d`, whose files are identical to `cbc437f` on `main`. Load was not monitored during the run, and other apps and coding sessions were open.

## Reproduce

```sh
just build clef
./air bench clef
```

[Inputs, answers and timings](benchmark.json)
