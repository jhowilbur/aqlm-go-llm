#!/usr/bin/env python3
"""Export a GLiNER (v2.1, uni-encoder span model) for the pure-Go engine, plus a reference.

Writes into --out (default models/gliner/<model name>):
  model.safetensors  every weight in float32, under the names GLiNER uses
  tokenizer.json     the Hugging Face tokenizer (Unigram SentencePiece)
  config.json        GLiNER config + encoder config + special token ids
and, with --oracle, gliner/testdata/oracle.json: words, token ids, logits and entities from
the Python model for a fixed set of texts, which the Go tests compare against.

Needs the `gliner` Python package (pip install gliner). Example:
  python3 scripts/gliner_export.py --model urchade/gliner_small-v2.1 --oracle
"""
import argparse, json, os

import torch
from gliner import GLiNER
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="urchade/gliner_small-v2.1")
ap.add_argument("--out", default=None)
ap.add_argument("--oracle", action="store_true", help="also write gliner/testdata/oracle.json")
args = ap.parse_args()

out = args.out or os.path.join("models", "gliner", args.model.split("/")[-1])
os.makedirs(out, exist_ok=True)

m = GLiNER.from_pretrained(args.model)
m.eval()
net = m.model
cfg = m.config
tok = m.data_processor.transformer_tokenizer

sd = {k: v.detach().float().contiguous() for k, v in net.state_dict().items()}
save_file(sd, os.path.join(out, "model.safetensors"))
with open(os.path.join(out, "tokenizer.json"), "w") as f:
    f.write(tok.backend_tokenizer.to_str())

bert = net.token_rep_layer.bert_layer.model.config
conf = {
    "gliner": {k: getattr(cfg, k) for k in ["max_width", "hidden_size", "span_mode", "subtoken_pooling",
                                             "max_len", "ent_token", "sep_token", "class_token_index",
                                             "embed_ent_token", "num_rnn_layers", "model_name"]},
    "encoder": {k: getattr(bert, k) for k in ["hidden_size", "num_hidden_layers", "num_attention_heads",
                                              "intermediate_size", "layer_norm_eps", "position_buckets",
                                              "max_relative_positions", "max_position_embeddings",
                                              "share_att_key", "pos_att_type", "relative_attention",
                                              "position_biased_input", "norm_rel_ebd", "hidden_act"]},
    "special": {"cls": tok.cls_token_id, "sep": tok.sep_token_id, "pad": tok.pad_token_id, "unk": tok.unk_token_id,
                "ent": tok.convert_tokens_to_ids(cfg.ent_token), "ent_sep": tok.convert_tokens_to_ids(cfg.sep_token)},
}
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(conf, f, indent=1)
print("wrote", out)

if not args.oracle:
    raise SystemExit

CASES = [
    ("Cristiano Ronaldo plays for Al Nassr in Riyadh since 2023.", ["person", "organization", "location", "date"]),
    ("Apple Inc. was founded by Steve Jobs, Steve Wozniak and Ronald Wayne in Cupertino, California on April 1, 1976.",
     ["person", "company", "city", "state", "date"]),
    ("The patient was prescribed 500 mg of amoxicillin twice daily for a sinus infection.",
     ["drug", "dosage", "frequency", "disease"]),
    ("Elon Musk's SpaceX launched the Falcon 9 rocket from Cape Canaveral, carrying 23 Starlink satellites into orbit.",
     ["person", "organization", "product", "location", "quantity"]),
    ("O Banco Central do Brasil manteve a taxa Selic em 10,5% na reunião de quarta-feira em Brasília.",
     ["organização", "taxa de juros", "percentual", "cidade", "data"]),
    ("Le président Emmanuel Macron a rencontré Olaf Scholz à Berlin pour discuter de l'Union européenne.",
     ["person", "location", "organization"]),
    ("Book a table for 4 people at Joe's Pizza on 5th Avenue tomorrow at 7:30 pm, my number is +1 (613) 555-0199.",
     ["number of people", "restaurant", "address", "date", "time", "phone number"]),
    ("naïve café owners in Zürich sold 3½ tonnes of crème brûlée — an all-time record 😀!",
     ["location", "food", "quantity", "occupation"]),
    (("In 2019, researchers at DeepMind, a subsidiary of Alphabet, published AlphaStar, which reached Grandmaster level "
      "in StarCraft II, a real-time strategy game developed by Blizzard Entertainment. The team, led by Oriol Vinyals, "
      "trained the agent on thousands of TPUs in London before evaluating it on the European Battle.net ladder against "
      "human players such as Grzegorz 'MaNa' Komincz and Dario 'TLO' Wünsch. ") * 2,
     ["person", "organization", "software", "video game", "location", "date", "hardware", "nickname"]),
]

cases = []
for text, labels in CASES:
    with torch.no_grad():
        ents = m.predict_entities(text, labels, threshold=0.5)
        # Re-run the same pipeline by hand to capture the tensors the Go code reproduces.
        words = [w for w, _, _ in m.data_processor.words_splitter(text)]
        batch = m.data_processor.collate_fn if False else None
        tokenized = m.data_processor.tokenize_inputs([words], [labels])
        ids = tokenized["input_ids"][0].tolist()
        words_mask = tokenized["words_mask"][0].tolist()
        L = len(words)
        K = cfg.max_width
        span_idx = torch.tensor([[(i, i + k) for i in range(L) for k in range(K)]])
        span_mask = torch.tensor([[(i + k) < L for i in range(L) for k in range(K)]])
        o = net(input_ids=tokenized["input_ids"], attention_mask=tokenized["attention_mask"],
                words_mask=tokenized["words_mask"], text_lengths=torch.tensor([[L]]),
                span_idx=span_idx, span_mask=span_mask)
        logits = o.logits[0]  # [L, K, C]
        tok_out = net.token_rep_layer(tokenized["input_ids"], tokenized["attention_mask"])[0]
    cases.append({
        "text": text, "labels": labels, "words": words, "input_ids": ids, "words_mask": words_mask,
        "token_rep_head": [row[:8] for row in tok_out.tolist()],
        "logits": [round(v, 5) for v in logits.flatten().tolist()],
        "entities": [{"start": e["start"], "end": e["end"], "text": e["text"], "label": e["label"],
                      "score": round(e["score"], 5)} for e in ents],
    })
    print(len(words), "words", len(ids), "tokens", len(ents), "entities")

os.makedirs("gliner/testdata", exist_ok=True)
with open("gliner/testdata/oracle.json", "w") as f:
    json.dump({"model": args.model, "cases": cases}, f, ensure_ascii=False)

# Tokenizer stress list: word -> ids, checked by the Go tokenizer test.
vocab_words = ["Hello", "wörld", "I.B.M", "naïve", "😀", "2023", "sports team", "<<ENT>>", "<<SEP>>",
               "Zürich", "3½", "crème", "brûlée", "—", "日本語", "Ωmega", "e\u0301", "ﬁ", "x" * 40,
               "COVID-19", "state-of-the-art", "snake_case_word", "Ünïcödé", "مرحبا", "привет", "שלום",
               "123456789", "3.14159", "@user", "#hashtag", "https", "don't", "l'Union", "Grandmaster"]
with open("gliner/testdata/words.txt", encoding="utf-8") if os.path.exists("gliner/testdata/words.txt") else open(os.devnull) as f:
    vocab_words += [w for w in f.read().split() if w]
tokcases = [{"word": w, "ids": tok([[w]], is_split_into_words=True, add_special_tokens=False)["input_ids"][0]}
            for w in vocab_words]
with open("gliner/testdata/tokenizer.json", "w") as f:
    json.dump(tokcases, f, ensure_ascii=False)
print("wrote gliner/testdata/oracle.json and tokenizer.json")
