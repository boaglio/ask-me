# ask-me

A tiny, fully offline Spring Boot app that answers questions about a fixed text
file (an RFC) using a small local LLM, run in-process via
[JLama](https://github.com/tjake/Jlama) — no external model server, no daemon,
no cloud API calls. One JAR, one process, plus a minimal dark-mode HTML front end.

## How it works

- `RfcQaService` loads `src/main/resources/rfc9110.txt` once at startup and
  downloads (first run only) + loads a local instruct model via JLama.
- Small documents are sent to the model whole as a system prompt. Large ones
  (like the bundled RFC 9110) are chunked at startup, embedded with a small
  local embedding model, and per question the ~5 most semantically similar
  chunks are used as context (see `askme.context.practical-max-tokens`).
- `GET /` serves the UI (`static/index.html`); `POST /api/ask` is the API.
- Pass `"language": "pt-BR"` to get the answer in Brazilian Portuguese
  (reliability is mixed — see Caveats).
- Every question/answer and a line of performance metrics is appended to
  `ask-me.log`.

## Scripts

| Script | Purpose |
|---|---|
| `./start.sh` | Builds (`mvn package`) and runs the app. `--skip-build` reuses the existing jar; any other flags pass straight through to the app (e.g. `./start.sh --skip-build --server.port=9090`). Always `cd`s to its own directory first, so `ask-me.log` and `./models/` land next to the script regardless of where it's invoked from. JVM heap is capped at 384MB (`-Xmx384m`). |
| `./package.sh` | Builds (unless `--skip-build`) and zips `start.sh` + the built jar + `./models/` into `ask-me-<version>.zip`, ready to copy to another machine and run there with `./start.sh --skip-build`. Requires `models/` to already be populated (run `./start.sh` once first). |

Equivalent to `start.sh`, by hand:

```bash
mvn clean package
java -Xmx384m --add-modules jdk.incubator.vector -jar target/ask-me-0.1.0.jar
```

First run downloads the model(s) into `./models/` — fully offline after that.
Requires Java 21+ (built/tested on Java 25).

## Try it

Open `http://localhost:8080/`, or:

```bash
curl -X POST http://localhost:8080/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What HTTP status code means Not Found?"}'
```

To point at your own document: replace `src/main/resources/rfc9110.txt` (or
change `askme.rfc.file`) and rebuild.

## Configuration (`application.properties`)

| Property | Default | Meaning |
|---|---|---|
| `askme.model.repo` | `tjake/Llama-3.2-1B-Instruct-JQ4` | HF repo id of the instruct model |
| `askme.embedding.model.repo` | `sentence-transformers/all-MiniLM-L6-v2` | HF repo id of the embedding model (retrieval mode only) |
| `askme.model.cache-dir` | `./models` | Where model(s) are downloaded/loaded from |
| `askme.rfc.file` | `rfc9110.txt` | Classpath-relative text file to answer questions about |
| `askme.generation.completion-tokens` | `512` | Reply token budget |
| `askme.generation.temperature` | `0.2` | Sampling temperature |
| `askme.context.practical-max-tokens` | `8000` | Prompt-token ceiling before switching to retrieval mode |

Override on the command line *after* `-jar app.jar`, e.g.
`./start.sh --skip-build --askme.model.repo=tjake/Qwen2.5-0.5B-Instruct-JQ4`.

## Logging

`ask-me.log` (plain append-only, one entry per question — see `logback-spring.xml`)
is written relative to the JVM's working directory, which is why `start.sh`
always `cd`s to its own directory first. If you launch the jar by hand from
elsewhere, check the startup console line `Q&A log will be written to: <path>`.
Don't `rm` the file while the app is running (Logback keeps the old fd open) —
truncate it instead: `> ask-me.log`.

## Caveats — read before relying on this

- **Quality/latency (measured, not projected):** on this dev machine's CPU,
  the default Llama-3.2-1B with capped top-5 retrieval answers RFC 9110
  questions correctly in ~60s. Uncapped retrieval (filling the whole context)
  was both 24x slower *and* less accurate. The smaller Qwen2.5-0.5B model is
  unreliable even on short documents. Neither model is hallucination-free; if
  correctness matters more than footprint, try the 3B tier
  (`tjake/Llama-3.2-3B-Instruct-JQ4`, not tested here).
- **JLama 0.8.4 embedding bug:** `embed()` throws on any input ≥249 tokens
  regardless of the model's real context window. Worked around via
  `RfcQaService.truncateForEmbedding()` (`EMBEDDING_SAFE_MAX_TOKENS = 240`).
  Re-verify if you bump `jlama.version`.
- **JLama 0.8.4 mojibake bug:** streaming decode sometimes mis-assembles
  multi-byte UTF-8 characters. Worked around unconditionally via
  `RfcQaService.repairMojibake()`. Re-verify if you bump `jlama.version`.
- **pt-BR answers are real but not reliable** against realistic multi-chunk
  retrieval context — the model tends to stay in English regardless of
  instruction wording/placement, even though it works fine on short, clean
  context. See `Language.instruction()` before changing the prompt.
- **Other known limitations:** chunk embeddings are truncated to ~240 tokens
  (so ranking mostly reflects each chunk's opening paragraph); no overlap
  between chunks; every request reprocesses context from scratch (no
  session/KV-cache reuse); CPU-only inference; uses JLama directly rather
  than Spring AI (no JLama integration exists there as of writing).
