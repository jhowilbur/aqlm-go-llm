package bpe

import (
	"fmt"
	"strings"
)

// Message is one chat turn with plain-text content.
type Message struct {
	Role    string // "system", "developer" (rendered as system), "user" or "assistant"
	Content string
	// Reasoning is an assistant turn's thinking text (reasoning_content); it
	// is rendered inside <think>...</think>.
	Reasoning string
}

// Reasoning efforts accepted by the Qwen4 template.
const (
	EffortXHigh = "xhigh"
	EffortHigh  = "high"
	EffortLow   = "low"
	EffortOff   = "off"
)

// ChatPrompt renders messages with the Qwen4 chat template
// (tokenizer.chat_template; copy in testdata/chat_template.jinja) for plain
// text system/user/assistant turns without tools or media.
//
// enableThinking=true renders "Reasoning effort is set to high." and opens
// the generation prompt with "<think>"; false renders effort "off" and
// closes it immediately ("<think></think>"), exactly as the template does
// for enable_thinking=true/false.
func ChatPrompt(messages []Message, addGenerationPrompt bool, enableThinking bool) string {
	effort := EffortHigh
	if !enableThinking {
		effort = EffortOff
	}
	s, err := ChatPromptEffort(messages, addGenerationPrompt, effort)
	if err != nil {
		// Only an unknown role gets here (the template raises an exception);
		// render it as a plain <|im_start|>role turn instead of failing.
		return chatPromptLenient(messages, addGenerationPrompt, effort)
	}
	return s
}

// ChatPromptEffort is ChatPrompt with an explicit reasoning effort
// ("xhigh", "high", "low" or "off"); it returns an error for an unknown
// effort or role, where the template raises an exception.
func ChatPromptEffort(messages []Message, addGenerationPrompt bool, effort string) (string, error) {
	switch effort {
	case EffortXHigh, EffortHigh, EffortLow, EffortOff:
	default:
		return "", fmt.Errorf("bpe: unexpected reasoning effort %q", effort)
	}
	for _, m := range messages {
		switch m.Role {
		case "system", "developer", "user", "assistant":
		default:
			return "", fmt.Errorf("bpe: unexpected message role %q", m.Role)
		}
	}
	return chatPromptLenient(messages, addGenerationPrompt, effort), nil
}

func chatPromptLenient(messages []Message, addGenerationPrompt bool, effort string) string {
	var b strings.Builder
	b.WriteString("<|im_start|>system\nReasoning effort is set to ")
	b.WriteString(effort)
	b.WriteString(".<|im_end|>\n")
	for _, m := range messages {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		switch role {
		case "assistant":
			b.WriteString("<|im_start|>assistant\n<think>")
			b.WriteString(jinjaTrim(m.Reasoning))
			b.WriteString("</think>")
			b.WriteString(jinjaTrim(m.Content))
			b.WriteString("<|im_end|>\n")
		default: // system, user (and anything else, leniently)
			b.WriteString("<|im_start|>")
			b.WriteString(role)
			b.WriteString("\n")
			b.WriteString(m.Content)
			b.WriteString("<|im_end|>\n")
		}
	}
	if addGenerationPrompt {
		b.WriteString("<|im_start|>assistant\n<think>")
		if effort == EffortOff {
			b.WriteString("</think>")
		}
	}
	return b.String()
}

// jinjaTrim mirrors Jinja's |trim filter (Python str.strip()).
func jinjaTrim(s string) string {
	return strings.TrimFunc(s, isPyWhitespace)
}

// isPyWhitespace matches Python's str.isspace() for single code points.
func isPyWhitespace(r rune) bool {
	switch r {
	case ' ', '\t', '\n', '\v', '\f', '\r', 0x1c, 0x1d, 0x1e, 0x1f, 0x85, 0xa0,
		0x1680, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000:
		return true
	}
	return r >= 0x2000 && r <= 0x200a
}
