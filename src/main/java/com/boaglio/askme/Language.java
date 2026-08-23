package com.boaglio.askme;

import java.util.Locale;

/** The language to answer in. Retrieval always uses the question as typed - see RfcQaService. */
public enum Language {
    EN,
    PT_BR;

    /** Parses a code like "en" or "pt-BR" from the API request; defaults to EN for null/blank/unknown. */
    public static Language fromCode(String code) {
        if (code == null || code.isBlank()) {
            return EN;
        }
        return switch (code.trim().toLowerCase(Locale.ROOT)) {
            case "pt-br", "pt_br", "pt" -> PT_BR;
            default -> EN;
        };
    }

    /**
     * Instruction placed at both the start and end of the system prompt (see RfcQaService.generate()).
     * Reliability is genuinely mixed with this 1B model, not just a wording problem - tested several
     * placements and phrasings (including a much more forceful "IMPORTANTE: EXCLUSIVAMENTE..." variant)
     * head-to-head against the same real retrieved context: against a short, clean, single-topic
     * context the model complied fully; against realistic ~4000-character retrieval-mode context
     * (5 disjoint chunks stitched together) it stayed in English regardless of instruction strength.
     * This looks like a genuine capacity ceiling - juggling "extract a fact from noisy multi-chunk
     * context" and "switch language" at once is apparently too much for a model this size - not
     * something further prompt tuning reliably fixes. See README.
     */
    String instruction() {
        return switch (this) {
            case EN -> "Respond in English.";
            case PT_BR -> "Responda somente em português do Brasil.";
        };
    }
}
