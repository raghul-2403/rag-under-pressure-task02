"""Run from the official RAGUnderPressure root. Only passages and questions enter ranking."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def encode(texts, model):
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model / "model.onnx"), options, providers=["CPUExecutionProvider"])
    batches = []
    for start in range(0, len(texts), 12):
        tokens = tokenizer.encode_batch(texts[start:start + 12])
        inputs = {name: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                  for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                     ("token_type_ids", "type_ids"))}
        hidden = session.run(None, inputs)[0]
        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        mean = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        batches.append(mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12))
    return np.vstack(batches)


def rank(query, scores, ids, sparse):
    if not query.strip():
        return []
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    return [ids[i] for i in order if not sparse or scores[i] > 0][:10]


def main(model):
    passages = read("generated/task06-passages.jsonl")
    questions = read("benchmarks/text/v1/questions.jsonl")
    ids = [p["passage_id"] for p in passages]
    pages = [p["text"] for p in passages]
    queries = [q["question"] for q in questions] + ["zqxvlorpium", "  ", "photosynthesis"]
    vec = TfidfVectorizer()
    docs = vec.fit_transform(pages)
    sparse = (vec.transform(queries) @ docs.T).toarray()
    vectors = encode(pages + queries, model)
    dense = vectors[len(ids):] @ vectors[:len(ids)].T
    for name, scores in (("tfidf", sparse), ("dense", dense)):
        rows = [rank(q, s, ids, name == "tfidf") for q, s in zip(queries, scores)]
        assert not rows[-2] and rows[-1]
        assert all(len(row) == len(set(row)) <= 10 for row in rows)
        if name == "tfidf":
            assert not rows[-3]
        print(name, "unknown:", rows[-3][:1], scores[-3].max(), "normal:", rows[-1][0])
        with Path(f"generated/task06-{name}-results.jsonl").open("w", encoding="utf8") as out:
            for q, row in zip(questions, rows):
                print(json.dumps({"question_id": q["question_id"], "passage_ids": row}), file=out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
