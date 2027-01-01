# Task 06 retrieval comparison

Run from the RAGUnderPressure root with Python 3.12.10 and the official NCERT_RAG_DATA directory. Clone the implementation beside this checkout as ragCode. The model directory holds the original MiniLM tokenizer and ONNX graph.

```bash
python -m pip install -r ../ragCode/task06/requirements.txt
mkdir -p model
curl -fL https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json -o model/tokenizer.json
curl -fL https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx -o model/model.onnx
python scripts/extract_pages.py --output generated/task06-passages.jsonl
python ../ragCode/task06/search.py model
for run in tfidf dense; do
  python scripts/validate_retrieval.py --passages generated/task06-passages.jsonl --results generated/task06-$run-results.jsonl
  python scripts/evaluate_retrieval.py --questions benchmarks/text/v1/questions.jsonl --qrels benchmarks/text/v1/qrels.jsonl --passages generated/task06-passages.jsonl --results generated/task06-$run-results.jsonl --benchmark-version text-v1 --json-output generated/task06-$run-report.json
done
```

The search command produces both rankings and runs assertions. Both returned a hit for `photosynthesis`, returned no hits for whitespace and produced at most ten distinct IDs per query. Both ranking files passed validation with 60 rows each.
