package com.boaglio.askme;

import com.hubspot.jinjava.Jinjava;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** Questions must reach the model as text, never as template code run by JLama's prompt renderer. */
class PromptTemplateInjectionTest {

    private static String render(String question) {
        return new Jinjava().render("{{ content }}", Map.of("content", question));
    }

    @Test
    void rendererEvaluatesRawQuestions() {
        // Documents why the escaping exists. If this starts failing, the renderer no longer needs it.
        assertEquals("49", render("{{ 7*7 }}"));
    }

    @ParameterizedTest
    @ValueSource(strings = {
        "{{ 7*7 }}",
        "{{{ 7*7 }}}",
        "{%- if true %}x{% endif %}",
        "{% raw %}{{ 7*7 }}{% endraw %}",
        "{# hidden #}{{ 7*7 }}",
        "{{# x #}{ 7*7 }}",
        "{{% if true %}{ 7*7 }}{% endif %}",
    })
    void templateCodeIsNotEvaluated(String question) {
        String safe = RfcQaService.neutralizeTemplateSyntax(question);
        assertEquals(safe, render(safe));
        assertEquals(question.replace(" ", ""), safe.replace(" ", ""));
    }

    @ParameterizedTest
    @ValueSource(strings = {"What is a 304 response?", "Is {\"a\": {\"b\": 1}} valid JSON?", "O que é \"ETag\"?"})
    void ordinaryQuestionsAreUnchanged(String question) {
        assertEquals(question, RfcQaService.neutralizeTemplateSyntax(question));
    }
}
