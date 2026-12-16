package bpe

import "strings"

type goldenInput struct {
	Name         string `json:"name"`
	Text         string `json:"text"`
	ParseSpecial bool   `json:"parse_special"`
}

// chatCases are the conversations checked against the Jinja template
// (testdata/chat_golden.json) and tokenized into golden.json.
var chatCases = []struct {
	Name     string
	Messages []Message
	AddGen   bool
	Thinking bool
}{
	{"user_thinking_on", []Message{{Role: "user", Content: "Olá! Qual é a capital da França?"}}, true, true},
	{"user_thinking_off", []Message{{Role: "user", Content: "Olá! Qual é a capital da França?"}}, true, false},
	{"system_user", []Message{
		{Role: "system", Content: "You are a helpful assistant. Answer briefly."},
		{Role: "user", Content: "Write a haiku about Go's garbage collector."},
	}, true, true},
	{"two_turns", []Message{
		{Role: "system", Content: "Tu es un assistant utile."},
		{Role: "user", Content: "Combien font 12 × 7 ?"},
		{Role: "assistant", Content: "  12 × 7 = 84.\n", Reasoning: "\nMultiplication simple : 12 × 7 = 84.\n"},
		{Role: "user", Content: "Et 84 ÷ 4 ?"},
	}, true, false},
}

func goldenInputs() []goldenInput {
	code := "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfor i := 0; i < 10; i++ {\n\t\tfmt.Println(i * i) // square\n\t}\n}\n"
	py := "def f(x):\n    if x > 0:\n        return x ** 2\n    return None\n\n\nclass A:\n    pass\n"
	in := []goldenInput{
		{Name: "empty", Text: ""},
		{Name: "hello", Text: "Hello world"},
		{Name: "hello_lead_space", Text: " Hello world"},
		{Name: "trailing_spaces", Text: "Hello world   "},
		{Name: "leading_trailing", Text: "   leading and trailing   "},
		{Name: "single_space", Text: " "},
		{Name: "only_spaces", Text: "     "},
		{Name: "newlines", Text: "\n\n\nline\n"},
		{Name: "mixed_ws", Text: "a \t b\t\tc  \n  d\r\n\r\ne \u00a0f\u3000g"},
		{Name: "en_sentence", Text: "The quick brown fox jumps over the lazy dog."},
		{Name: "en_paragraph", Text: "Tokenization splits text into pieces; byte-level BPE never fails, because every byte has a token!"},
		{Name: "contractions", Text: "It's what they're doing: we've, I'll, he'd, I'm, can't, don't."},
		{Name: "contractions_upper", Text: "IT'S THEY'RE WE'VE I'LL HE'D I'M CAN'T 'S 'T 'Re 'vE 'lL"},
		{Name: "apostrophe_edge", Text: "' 's'x rock'n'roll ''"},
		{Name: "pt_br", Text: "Olá, você está bem? A ação é rápida: coração, pão, avó, açúcar e não."},
		{Name: "pt_br_upper", Text: "SÃO PAULO É ÓTIMO! Atenção à configuração."},
		{Name: "fr", Text: "Bonjour, ça va ? L'élève a reçu un cadeau à Noël — c'est génial !"},
		{Name: "fr_quotes", Text: "« Où êtes-vous ? » demanda-t-il, l'œil vif."},
		{Name: "numbers_small", Text: "1 12 123 1234 12345"},
		{Name: "numbers_float", Text: "pi=3.14159 e=2.71828 -0.5"},
		{Name: "numbers_grouped", Text: "1,000,000 and 1.000.000 and 1 000 000"},
		{Name: "numbers_mixed", Text: "abc123def 4x4 v1.2.3 2026-12-16 10:30pm"},
		{Name: "unicode_digits", Text: "٣٤٥ ①②③ ½ ²³ Ⅻ"},
		{Name: "code_go", Text: code},
		{Name: "code_python", Text: py},
		{Name: "code_json", Text: `{"key": [1, 2.5, true, null], "nested": {"a": "b\n"}}`},
		{Name: "code_html", Text: "<div class=\"x\">&nbsp;<br/></div>"},
		{Name: "code_shell", Text: "ls -la | grep -v '^d' && echo $HOME >> /tmp/x.log 2>&1"},
		{Name: "punct_runs", Text: "Wait... what?!?! (really) [yes] {no} -- ++ ==> <== ### ***"},
		{Name: "punct_newline", Text: "end.\n\nNext:\n- item\n* item2\r\n"},
		{Name: "emoji", Text: "I ❤️ Go 🚀🔥 👍🏽 👨‍👩‍👧‍👦 🇧🇷"},
		{Name: "cjk_zh", Text: "你好，世界！今天天气很好。"},
		{Name: "cjk_ja", Text: "こんにちは、世界。カタカナとひらがな、漢字。"},
		{Name: "cjk_ko", Text: "안녕하세요 세계"},
		{Name: "mixed_scripts", Text: "Привет мир! مرحبا بالعالم שלום עולם नमस्ते दुनिया"},
		{Name: "combining_marks", Text: "e\u0301 a\u0300 cafe\u0301 n\u0303o"},
		{Name: "greek_math", Text: "∀x∈ℝ: x² ≥ 0, ∑ αβγ ≈ π"},
		{Name: "url_email", Text: "https://example.com/path?q=1&r=two#frag user@mail.example.org"},
		{Name: "long_word", Text: "Pneumonoultramicroscopicsilicovolcanoconiosis supercalifragilisticexpialidocious"},
		{Name: "repeated", Text: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
		{Name: "repeated_ws", Text: "x" + strings.Repeat(" ", 40) + "y" + strings.Repeat("\t", 9) + "z"},
		{Name: "control_chars", Text: "a\x00b\x01c\x7fd\x1be[0m"},
		{Name: "invalid_utf8", Text: "ok\xff\xfeok\xc3("},
		{Name: "special_off", Text: "<|im_start|>user\nhi<|im_end|>"},
		{Name: "special_on", Text: "<|im_start|>user\nhi<|im_end|>", ParseSpecial: true},
		{Name: "think_off", Text: "<think>reasoning</think>answer"},
		{Name: "think_on", Text: "<think>reasoning</think>answer", ParseSpecial: true},
		{Name: "think_slash_on", Text: "/think and /no_think <think>\n\n</think>\n\n", ParseSpecial: true},
		{Name: "special_adjacent_on", Text: "<|im_end|><|im_start|><|endoftext|>x", ParseSpecial: true},
		{Name: "special_partial", Text: "<|im_start| <|im_end <|endoftext|", ParseSpecial: true},
		{Name: "tool_call_tags_on", Text: "<tool_call>\n<function=get>\n</function>\n</tool_call>", ParseSpecial: true},
		{Name: "vision_tokens_on", Text: "<|vision_start|><|image_pad|><|vision_end|>describe", ParseSpecial: true},
		{Name: "vision_tokens_off", Text: "<|vision_start|><|image_pad|><|vision_end|>describe"},
		{Name: "markdown", Text: "# Title\n\n**bold** _it_ `code` > quote\n\n| a | b |\n|---|---|\n"},
		{Name: "latex", Text: `\frac{a}{b} + \sqrt{x^2 + y^2} = \int_0^\infty e^{-t} dt`},
		{Name: "pt_mixed_code", Text: "// Função que calcula a média\nfunc média(xs []float64) float64 { return 0 }"},
	}
	for _, c := range chatCases {
		in = append(in, goldenInput{Name: "chat_" + c.Name, Text: ChatPrompt(c.Messages, c.AddGen, c.Thinking), ParseSpecial: true})
	}
	return in
}
