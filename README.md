# Ember

Ember is a small C++20 inference engine with a local tool-calling harness. It follows the progression from linear algebra kernels to autoregressive decoding in [Deep Learning Systems](https://dlsyscourse.org/lectures/).

## Build and run

Use CMake 3.24 or newer and a C++20 compiler on macOS or Linux. The build uses a vendored JSON header and the checked-in demo weights. On macOS, Metal is enabled by default. Pass `-DEMBER_ENABLE_METAL=OFF` for a CPU-only build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

```sh
./build/ember tokenize examples/demo.merges 'Hello 🌎'
./build/ember generate examples/demo.ember 'say hello'
./build/ember run examples/demo.ember 'add 2 and 3'
./build/ember run examples/demo.ember 'add 2 and 3' metal
```

`generate` prints `Hello!`. The harness prints `tool add {"a":2,"b":3} -> 5` to stderr and `The sum is 5.` to stdout. Select `scalar` to exercise the reference kernel or `cpu` to use NEON where available.

The demo checkpoint has 30,496 float32 parameters, two transformer blocks, and a 128-token context. It is deliberately trained on a fixed set of prompts. Try `say hello`, `add 2 and 3`, `add 7 and 4`, `add 1 and 8`, or `add 6 and 6` with `run`. To regenerate the paired checkpoint and merge file, run `python scripts/train_demo.py` in an environment with PyTorch. The script verifies greedy completions before exporting.

## Call the tools directly

```sh
./build/ember mcp-list
./build/ember mcp-call add '{"a":19,"b":23}'
./build/ember mcp-call search_notes '{"embedding":[1,0,0],"k":2}'
```

The vector query returns `kv-cache` and `metal`. The example uses three hand-authored embedding features for inference, tokenization, and tool calling. The underlying cosine index accepts any fixed-dimensional float embedding and keeps its entries in memory.

To connect another MCP client, point its stdio executable at the absolute path to `build/ember` with argument `mcp-serve`. The implementation targets MCP `2025-11-25` with initialization, tool discovery, and text tool results. [MCP lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) · [MCP tools](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

## Architecture

```mermaid
flowchart LR
    Prompt --> Tokenizer
    Tokenizer --> Decoder
    Decoder --> Backend["Scalar / NEON / Metal"]
    Decoder --> Harness
    Harness --> Client["MCP client"]
    Client <-->|stdio| Server["MCP server"]
    Server --> Add["add"]
    Server --> Index["search_notes"]
    Harness -->|tool observation| Tokenizer
```

- **Tokenizer.** Bytes 0–255 cover any input. IDs 256 and 257 mark BOS and EOS. Each line of the merge file defines one ranked pair. Encoding applies the best available pair and decoding expands merge IDs back to bytes.
- **Decoder.** The checkpoint stores token and learned positional embeddings, pre-normalized attention and feed-forward blocks, and a final RMSNorm. The token embeddings also project the final state to logits. Each session owns its KV cache. For position `p`, attention scans `p + 1` cached positions per head. Cache storage is `2 × layers × context × width × sizeof(float)`. [Transformers and attention](https://dlsyscourse.org/slides/transformers.pdf)
- **Backend.** The shared contract is row-major matrix-vector multiplication. NEON processes four floats per vector and handles the tail with scalar operations. Metal assigns one SIMD group per output row, reuses its pipeline, and copies through shared buffers for each synchronous projection. Attention and the KV cache live on the CPU. [Course hardware acceleration lecture](https://dlsyscourse.org/slides/11-hardware-acceleration.pdf) · [Apple Metal compute guide](https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu)
- **Harness.** The model returns ordinary answer text or an Ember JSON envelope with `tool` and `arguments`. The harness checks the envelope, the host allowlist, and the call budget before using MCP. It JSON-encodes the result and appends it to the existing decoder session. The trained demo can select `add`. The CLI exposes `search_notes` through MCP directly.
- **Vector index.** Upsert normalizes vectors once. Search normalizes the query, scores every row with a dot product, and partially sorts the top results, with ties ordered by ID.

### Checkpoint layout

`EMBER001` is followed by six little-endian unsigned 32-bit integers for vocabulary, context, width, heads, hidden width, and layers. The remaining bytes are little-endian float32 weights in row-major order. The tensors are token embeddings, positional embeddings, then each layer’s attention norm, QKV, attention output, feed-forward norm, up projection and down projection, followed by final norm. Place the corresponding `.merges` file beside the checkpoint.

## Interview walkthrough

Run `git log --oneline --reverse` to follow the build in order. Each milestone has a short walkthrough topic.

| Commit | What to explain |
| --- | --- |
| `6fc510e` | Compare the scalar reference and the NEON dot product, including the tail. |
| `e5cf161` | Trace ranked merges and explain byte fallback with a UTF-8 example. |
| `f3818ff` | Follow one Metal dispatch and identify the copies and synchronization. |
| `efff00c` | Follow one token through QKV, causal attention, residuals, and logits. |
| `fcee8df` | Explain tied embeddings, greedy decoding, and the PyTorch export. |
| `8babf03` | Walk through MCP initialization, request IDs, and tool discovery. |
| `08cefd6` | Trace model JSON, host dispatch, and observation feedback into the same cache. |
| `fcd9a58` | Explain cosine normalization, exact top-k, and when a linear scan is sufficient. |
