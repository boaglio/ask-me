package com.boaglio.askme;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api")
public class AskController {

    private final RfcQaService rfcQaService;

    public AskController(RfcQaService rfcQaService) {
        this.rfcQaService = rfcQaService;
    }

    @PostMapping("/ask")
    public ResponseEntity<AskResponse> ask(@RequestBody AskRequest request) {
        if (request == null || request.question() == null || request.question().isBlank()) {
            return ResponseEntity.badRequest().build();
        }
        String answer = rfcQaService.answer(request.question(), Language.fromCode(request.language()));
        return ResponseEntity.ok(new AskResponse(answer));
    }

    /** {@code language}: "en" (default) or "pt-BR" for Brazilian Portuguese. Unknown/blank falls back to English. */
    public record AskRequest(String question, String language) {}

    public record AskResponse(String answer) {}
}
