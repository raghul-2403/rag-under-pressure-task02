# NCERT Biology Dataset Explorer (Task 02)

Script for exploring and validating the NCERT Biology dataset (ncert-bio-v1) for RAGUnderPressure Task 02.

## Setup

Install dependencies:
python -m pip install -r requirements.txt

Provide paths to NCERT_RAG_DATA (via --data-root), data/manifest.json (via --manifest), and data/pages.jsonl (via --pages).

## Run Commands

Full check and sample pages:
python explore_dataset.py --data-root ..\RAGUnderPressure --manifest ..\RAGUnderPressure\data\manifest.json --pages ..\RAGUnderPressure\data\pages.jsonl

Empty folder test:
mkdir empty_data -Force
python explore_dataset.py --data-root .\empty_data --manifest ..\RAGUnderPressure\data\manifest.json --pages ..\RAGUnderPressure\data\pages.jsonl
