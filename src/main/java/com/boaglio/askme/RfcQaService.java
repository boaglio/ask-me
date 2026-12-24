package com.boaglio.askme;

import com.github.tjake.jlama.model.AbstractModel;
import com.github.tjake.jlama.model.ModelSupport;
import com.github.tjake.jlama.model.functions.Generator;
import com.github.tjake.jlama.safetensors.DType;
import com.github.tjake.jlama.safetensors.SafeTensorSupport;
import com.github.tjake.jlama.safetensors.prompt.PromptContext;
import com.github.tjake.jlama.safetensors.prompt.PromptSupport;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Service;
import org.springframework.util.StreamUtils;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.stream.Collectors;

/**
 * Loads a single fixed RFC text file and a small local LLM (via JLama, no external
 * process/daemon required) once at startup, then answers ad-hoc questions grounded
 * in that text. Everything runs in-process and fully offline after the model has
 * been downloaded once.
 *
 * <p>Small documents are sent to the model whole. Documents too big to fit the
 * model's context window are split into paragraph-packed chunks at startup, each
 * embedded once with a small local embedding model; each question is then embedded
 * too and answered using the chunks whose embeddings are most similar (cosine
 * similarity) - simple offline semantic retrieval, still no vector store, still no
 * cloud calls, just a second (much smaller) local model alongside the first.
 */
@Service
public class RfcQaService {

    private static final Logger log = LoggerFactory.getLogger(RfcQaService.class);
    /** Every question and answer (or failure) is recorded here - see logback-spring.xml. */
    private static final Logger qaLog = LoggerFactory.getLogger("askme.qa");

    private static final int CHUNK_CHAR_LIMIT = 4000; // ~1000 tokens per chunk
    private static final int PROMPT_OVERHEAD_TOKENS = 500; // instructions/labels/chat-template/question overhead
    // Cap retrieval to a handful of top-scoring chunks instead of filling the whole context budget:
    // past the top few, extra chunks are usually noise, and every extra token here is extra CPU
    // prefill time for no accuracy gain - measured at ~25min/question when this was left to fill a
    // 32K window, vs. a minute or so for a handful of focused chunks.
    private static final int MAX_RETRIEVED_CHUNKS = 5;
    // See truncateForEmbedding() - a hard-verified safe ceiling for JLama 0.8.4's embedding path,
    // not derived from the model's own (larger, but broken past this point) declared context length.
    private static final int EMBEDDING_SAFE_MAX_TOKENS = 240;

    @Value("${askme.model.repo}")
    private String modelRepo;

    @Value("${askme.embedding.model.repo:sentence-transformers/all-MiniLM-L6-v2}")
    private String embeddingModelRepo;

    @Value("${askme.model.cache-dir}")
    private String modelCacheDir;

    @Value("classpath:${askme.rfc.file}")
    private Resource rfcResource;

    /** How many *new* tokens to leave room for beyond the prompt itself. */
    @Value("${askme.generation.completion-tokens:512}")
    private int completionTokenBudget;

    @Value("${askme.generation.temperature:0.2}")
    private float temperature;

    /**
     * Upper bound on how many prompt tokens we're willing to send in one go, regardless of how
     * big the model's own context window is. A bigger-context model can technically fit a whole
     * large RFC, but prefilling 100K+ tokens on CPU is a many-minutes-per-question cost for no
     * accuracy benefit over a focused retrieval pass - so this caps full-document mode and forces
     * retrieval past this size even when the raw context window would allow more.
     */
    @Value("${askme.context.practical-max-tokens:8000}")
    private int practicalMaxTokens;

    private AbstractModel model;
    private AbstractModel embeddingModel;
    private String rfcText;
    private int contextLength;
    private int wholeDocTokens;

    /** Non-null only when {@link #rfcText} doesn't fit whole in the context window. */
    private List<String> chunks;
    /** Real tokenizer counts per chunk (index-aligned with {@link #chunks}), computed once at startup. */
    private List<Integer> chunkTokenCounts;
    /** Embedding vector per chunk (index-aligned with {@link #chunks}), computed once at startup. */
    private List<float[]> chunkEmbeddings;

    @PostConstruct
    public void init() throws IOException {
        // logback-spring.xml anchors ask-me.log to this same ${user.dir} - announced here so it's
        // never a mystery which file is being written, especially if the app is launched from a
        // different working directory than expected (an IDE run config, a script invoked from
        // elsewhere, ...) and ask-me.log doesn't show up where someone expects it.
        log.info("Q&A log will be written to: {}/ask-me.log", System.getProperty("user.dir"));

        log.info("Loading RFC text from {}", rfcResource);
        rfcText = StreamUtils.copyToString(rfcResource.getInputStream(), StandardCharsets.UTF_8);

        log.info("Downloading (if needed) and loading model '{}' into '{}' ...", modelRepo, modelCacheDir);
        File modelDir = SafeTensorSupport.maybeDownloadModel(modelCacheDir, modelRepo);
        // F32 working memory / I8 activation quantization: a reasonable CPU-friendly default
        // for an already-quantized (JQ4) model checkpoint.
        this.model = ModelSupport.loadModel(modelDir, DType.F32, DType.I8);
        contextLength = model.getConfig().contextLength;

        int budgetTokens = Math.min(practicalMaxTokens, contextLength - completionTokenBudget - PROMPT_OVERHEAD_TOKENS);
        wholeDocTokens = model.getTokenizer().encode(rfcText).length;
        if (wholeDocTokens <= budgetTokens) {
            chunks = null;
            log.info(
                "Model ready ({} token context window). RFC is {} tokens - fits whole, using full-document mode.",
                contextLength,
                wholeDocTokens
            );
        } else {
            chunks = chunkText(rfcText);
            chunkTokenCounts = new ArrayList<>(chunks.size());
            for (String chunk : chunks) {
                chunkTokenCounts.add(model.getTokenizer().encode(chunk).length);
            }

            log.info("Downloading (if needed) and loading embedding model '{}' ...", embeddingModelRepo);
            File embeddingModelDir = SafeTensorSupport.maybeDownloadModel(modelCacheDir, embeddingModelRepo);
            this.embeddingModel = ModelSupport.loadEmbeddingModel(embeddingModelDir, DType.F32, DType.F32);
            // Embedding models have a much smaller usable input length than the LLM - chunks sized for
            // the LLM's context routinely exceed it, so each chunk is truncated to what the embedder can
            // actually take (see truncateForEmbedding()) before being embedded. The full (untruncated)
            // chunk text is still what's sent to the LLM as context - only the embedding used for
            // ranking is based on the truncated (typically opening) portion.
            log.info(
                "Embedding model ready (declared {} token context window; capping embedding input at {} "
                    + "tokens - see truncateForEmbedding()).",
                embeddingModel.getConfig().contextLength,
                EMBEDDING_SAFE_MAX_TOKENS
            );

            chunkEmbeddings = new ArrayList<>(chunks.size());
            for (String chunk : chunks) {
                chunkEmbeddings.add(embeddingModel.embed(truncateForEmbedding(chunk), Generator.PoolingType.AVG));
            }

            log.info(
                "Model ready ({} token context window). RFC is {} tokens, too big to fit whole - split into {} "
                    + "chunks and embedded each one; each question will retrieve the most semantically "
                    + "relevant excerpts instead of the full text.",
                contextLength,
                wholeDocTokens,
                chunks.size()
            );
        }
    }

    @PreDestroy
    public void shutdown() throws IOException {
        if (model != null) {
            model.close();
        }
        if (embeddingModel != null) {
            embeddingModel.close();
        }
    }

    /**
     * Answers a question grounded in the loaded RFC text (whole document, or the most
     * relevant excerpts of it if it's too big to fit the model's context window).
     * Each call is a fresh, stateless generation (its own session id). Every question
     * and answer (or failure) is appended to ask-me.log.
     */
    public String answer(String question, Language language) {
        if (model == null) {
            throw new IllegalStateException("Model is not loaded yet");
        }

        long start = System.currentTimeMillis();
        List<ScoredChunk> selected = List.of();
        String context = null;
        long retrievalMs = 0;

        try {
            if (chunks == null) {
                context = rfcText;
            } else {
                // Retrieval always uses the question as typed, in whatever language it's in - the
                // embedding model (all-MiniLM-L6-v2) is English-trained, so a non-English question
                // embeds into the same space only approximately. `language` only controls the
                // reply's language, not how retrieval works. See README for how well this held up.
                long retrievalStart = System.currentTimeMillis();
                RetrievalResult retrieval = retrieveContext(question);
                retrievalMs = System.currentTimeMillis() - retrievalStart;
                context = retrieval.context();
                selected = retrieval.selected();
            }

            Generator.Response response = generate(question, context, chunks != null, language);
            String answerText = repairMojibake(response.responseText);
            long totalMs = System.currentTimeMillis() - start;
            logQa(question, response, answerText, selected, context, language, retrievalMs, totalMs);
            return answerText;
        } catch (RuntimeException e) {
            long totalMs = System.currentTimeMillis() - start;
            qaLog.info(
                "Q: {}\nERROR: {}\n{}\nmetrics: mode={}, language={}, retrievalTimeMs={}, totalTimeMs={}",
                question,
                e.getMessage(),
                contextSection(selected, context),
                modeLabel(selected),
                language,
                retrievalMs,
                totalMs
            );
            throw e;
        }
    }

    private void logQa(
        String question,
        Generator.Response r,
        String answerText,
        List<ScoredChunk> selected,
        String context,
        Language language,
        long retrievalMs,
        long totalMs
    ) {
        double promptTokPerSec = r.promptTimeMs > 0 ? r.promptTokens / (r.promptTimeMs / 1000.0) : 0;
        double genTokPerSec = r.generateTimeMs > 0 ? r.generatedTokens / (r.generateTimeMs / 1000.0) : 0;
        qaLog.info(
            "Q: {}\n{}\nA: {}\nmetrics: mode={}, language={}, finishReason={}, promptTokens={}, generatedTokens={}, "
                + "retrievalTimeMs={}, promptTimeMs={}, generateTimeMs={}, totalTimeMs={}, promptTokPerSec={}, genTokPerSec={}",
            question,
            contextSection(selected, context),
            answerText,
            modeLabel(selected),
            language,
            r.finishReason,
            r.promptTokens,
            r.generatedTokens,
            retrievalMs,
            r.promptTimeMs,
            r.generateTimeMs,
            totalMs,
            String.format(Locale.ROOT, "%.1f", promptTokPerSec),
            String.format(Locale.ROOT, "%.1f", genTokPerSec)
        );
    }

    /**
     * Works around a JLama 0.8.4 bug where the streaming per-token decode path used inside
     * {@code AbstractModel.generate()} (its stateful {@code Tokenizer.decode(long)} overload,
     * called once per generated token) sometimes mis-assembles multi-byte UTF-8 characters -
     * e.g. "ê" (bytes 0xC3 0xAA) comes back as two separate characters "Ã" + "ª" instead of one
     * "ê", the classic "each raw byte reinterpreted as its own Latin-1 codepoint" mojibake
     * pattern. Reversing that specific transform (treat the string's chars as Latin-1 byte
     * values, then decode those bytes as UTF-8) repairs it. Only applied when the
     * reinterpretation is itself valid UTF-8 (no decode errors) - genuinely correct text
     * essentially never round-trips this way by accident, so this is a safe no-op on
     * already-correct output, including all pure-ASCII text (verified: both cases pass
     * through unchanged). Encountered via the Brazilian Portuguese answer mode; every
     * response is repaired regardless of language since the bug isn't language-specific.
     */
    private static String repairMojibake(String text) {
        byte[] asLatin1 = text.getBytes(StandardCharsets.ISO_8859_1);
        try {
            CharsetDecoder decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
            return decoder.decode(ByteBuffer.wrap(asLatin1)).toString();
        } catch (CharacterCodingException e) {
            return text;
        }
    }

    /** Renders exactly what was sent to the model as context, for auditing retrieval quality. */
    private String contextSection(List<ScoredChunk> selected, String context) {
        if (chunks == null) {
            return "CONTEXT: full document (" + wholeDocTokens + " tokens, unchanged per question, see " + rfcResource.getFilename() + ")";
        }
        if (context == null) {
            return "CONTEXT: (retrieval did not run)";
        }
        String indices = selected.stream()
            .map(c -> c.index() + "(" + String.format(Locale.ROOT, "%.3f", c.similarity()) + ")")
            .collect(Collectors.joining(", "));
        return "CONTEXT: chunks [" + indices + "] of " + chunks.size() + " (index(cosine similarity))\n" + context;
    }

    private String modeLabel(List<ScoredChunk> selected) {
        return chunks == null ? "full-document" : "retrieval(" + selected.size() + "/" + chunks.size() + " chunks)";
    }

    private Generator.Response generate(String question, String context, boolean isExcerpt, Language language) {
        // The language directive is repeated at BOTH the start and the end of the system prompt -
        // start-only was ignored outright and end-only was only partially followed in testing, so
        // this is a real improvement over either alone. It is NOT a full fix, though: against
        // realistic noisy multi-chunk retrieved context this 1B model still sometimes answers in
        // English regardless of instruction placement or strength - see Language.instruction() and
        // the README for what was actually tested. Don't drop either occurrence without re-testing.
        String instruction = language.instruction();
        String systemPrompt = (isExcerpt
            ? """
              %s

              You are a helpful assistant that answers questions strictly based on the RFC excerpts below.
              These are the most relevant excerpts found for this question, not the full document - the
              answer may not be among them. Only use information contained in these excerpts. If the answer
              is not in them, say you don't know instead of guessing.

              RFC EXCERPTS:
              %s

              %s
              """
            : """
              %s

              You are a helpful assistant that answers questions strictly based on the RFC text below.
              Only use information contained in this text. If the answer is not in the text, say you
              don't know instead of guessing.

              RFC TEXT:
              %s

              %s
              """).formatted(instruction, context, instruction);

        PromptSupport promptSupport = model.promptSupport()
            .orElseThrow(() -> new IllegalStateException("Loaded model does not support chat-style prompting"));

        PromptContext promptContext = promptSupport.builder()
            .addSystemMessage(systemPrompt)
            .addUserMessage(neutralizeTemplateSyntax(question))
            .build();

        // JLama's `ntokens` argument is a TOTAL budget (prompt + completion) that the
        // encoded prompt must fit strictly under, not just a "max new tokens" cap - so
        // we size it off the real prompt length rather than a fixed constant.
        int promptTokens = model.getTokenizer().encode(promptContext.getPrompt()).length;
        int ntokens = Math.min(contextLength, promptTokens + completionTokenBudget);
        if (promptTokens >= ntokens) {
            throw new IllegalArgumentException(
                "The RFC text plus question (" + promptTokens + " tokens) doesn't leave room for a reply within "
                    + "this model's " + contextLength + "-token context window."
            );
        }

        return model.generate(UUID.randomUUID(), promptContext, temperature, ntokens);
    }

    /**
     * JLama renders the chat prompt with Jinjava, which also evaluates template code found inside
     * the messages themselves: a question containing "{{ 7*7 }}" reached the model as "49". Splitting
     * the opening delimiters ("{{", "{%", "{#") keeps the question readable but no longer executable.
     */
    static String neutralizeTemplateSyntax(String text) {
        return text.replaceAll("\\{(?=[{%#])", "{ ");
    }

    /** Splits text on blank lines and greedily packs paragraphs into ~CHUNK_CHAR_LIMIT-sized chunks. */
    private static List<String> chunkText(String text) {
        String[] paragraphs = text.split("\\n\\s*\\n");
        List<String> result = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        for (String paragraph : paragraphs) {
            if (!current.isEmpty() && current.length() + paragraph.length() > CHUNK_CHAR_LIMIT) {
                result.add(current.toString());
                current = new StringBuilder();
            }
            current.append(paragraph).append("\n\n");
        }
        if (!current.isEmpty()) {
            result.add(current.toString());
        }
        return result;
    }

    private record RetrievalResult(String context, List<ScoredChunk> selected) {}

    /**
     * Truncates text to a length the embedding model can actually embed. This is deliberately NOT
     * derived from the model's declared {@code contextLength} (512 for MiniLM): empirically, JLama
     * 0.8.4's embedding path throws {@code ArrayIndexOutOfBoundsException} on every input from 249
     * tokens up, regardless of the model's stated window - a batching bug in the embed() path, not a
     * real capacity limit. {@link #EMBEDDING_SAFE_MAX_TOKENS} is a hard-verified ceiling comfortably
     * below that break point (confirmed working up to 248, broken at every length from 249 on).
     */
    private String truncateForEmbedding(String text) {
        long[] encoded = embeddingModel.getTokenizer().encode(text);
        if (encoded.length <= EMBEDDING_SAFE_MAX_TOKENS) {
            return text;
        }
        return embeddingModel.getTokenizer().decode(Arrays.copyOfRange(encoded, 0, EMBEDDING_SAFE_MAX_TOKENS));
    }

    /** Semantic search: embeds the question and ranks chunks by cosine similarity to it. */
    private RetrievalResult retrieveContext(String question) {
        float[] questionEmbedding = embeddingModel.embed(truncateForEmbedding(question), Generator.PoolingType.AVG);
        int budgetTokens = contextLength - completionTokenBudget - PROMPT_OVERHEAD_TOKENS;

        List<ScoredChunk> ranked = new ArrayList<>();
        for (int i = 0; i < chunks.size(); i++) {
            double similarity = cosineSimilarity(questionEmbedding, chunkEmbeddings.get(i));
            ranked.add(new ScoredChunk(i, chunks.get(i), similarity, chunkTokenCounts.get(i)));
        }
        ranked.sort(Comparator.comparingDouble(ScoredChunk::similarity).reversed());

        List<ScoredChunk> selected = new ArrayList<>();
        int usedTokens = 0;
        for (ScoredChunk c : ranked) {
            if (selected.size() >= MAX_RETRIEVED_CHUNKS) break;
            if (usedTokens + c.tokens() > budgetTokens && !selected.isEmpty()) break;
            selected.add(c);
            usedTokens += c.tokens();
        }
        selected.sort(Comparator.comparingInt(ScoredChunk::index));

        StringBuilder sb = new StringBuilder();
        int lastIndex = -1;
        for (ScoredChunk c : selected) {
            if (lastIndex >= 0 && c.index() != lastIndex + 1) {
                sb.append("[... omitted ...]\n\n");
            }
            sb.append(c.text()).append("\n");
            lastIndex = c.index();
        }
        return new RetrievalResult(sb.toString(), selected);
    }

    private record ScoredChunk(int index, String text, double similarity, int tokens) {}

    private static double cosineSimilarity(float[] a, float[] b) {
        double dot = 0, normA = 0, normB = 0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        return dot / (Math.sqrt(normA) * Math.sqrt(normB));
    }
}
