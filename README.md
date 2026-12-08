[![CI](https://github.com/krishnav19/sentiment-analysis-api/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnav19/sentiment-analysis-api/actions)

# Sentiment Analysis API
Install requirements, run python train.py to fine-tune DistilBERT on IMDb (2,000 training and 500 test samples), then docker compose up --build. Open http://localhost:8000/docs. Run pytest -q for four API tests using mocked inference. Accuracy, Docker build and cloud deployment have not yet been verified. Local development only; add authentication and secure secrets before public deployment. AI-assisted implementation pending review.

## Status
Initial implementation. CI status and real-data metrics must be checked before claiming verified results.
