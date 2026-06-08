# Full Pipeline helper script for IELTS Essay Scoring (Baseline)
# Run these commands step-by-step to train the models from scratch.

Write-Host "=== Step 1: Ingesting Hugging Face Raw Dataset ===" -ForegroundColor Green
python scripts/ingest_datasets.py --hf-path data/raw/chillies_hf_train.csv --output data/processed/essays_base.csv

Write-Host "`n=== Step 2: Training N-gram Language Model ===" -ForegroundColor Green
python scripts/train_ngram_lm.py

Write-Host "`n=== Step 3: Training Word2Vec Embeddings ===" -ForegroundColor Green
python scripts/train_word2vec.py

Write-Host "`n=== Step 4: Annotating Essays (POS, Dependency, Grammar errors) ===" -ForegroundColor Green
python scripts/annotate_essays.py

Write-Host "`n=== Step 5: Building NLP Features ===" -ForegroundColor Green
python scripts/build_features.py --essays data/processed/essays_base.csv --output data/processed/features.csv

Write-Host "`n=== Step 6: Training Classical Baseline Models (Ridge, XGBoost) ===" -ForegroundColor Green
python scripts/train_classical_baseline.py --model ridge
python scripts/train_classical_baseline.py --model xgb

Write-Host "`n=== Step 7: Evaluating Classical Baseline Models ===" -ForegroundColor Green
python scripts/evaluate_classical_baseline.py --model-path outputs/module06/ridge_model.joblib --output-path outputs/module06/ridge_eval.json
python scripts/evaluate_classical_baseline.py --model-path outputs/module06/xgb_model.joblib --output-path outputs/module06/xgb_eval.json

Write-Host "`n=== Step 8: Running Inference Demo on a Sample Essay ===" -ForegroundColor Green
python scripts/demo/demo_scoring.py

Write-Host "`n=== Pipeline complete! ===" -ForegroundColor Green
