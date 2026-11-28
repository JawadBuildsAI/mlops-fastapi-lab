---
title: MLOps FastAPI Lab
emoji: 🌿
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Iris FastAPI Deployment

This project trains a small scikit-learn Iris classifier and serves it with FastAPI.

## Train the model

```bash
python3 train_model.py
```

## Run locally

```bash
uvicorn main:app --host 0.0.0.0 --port 7860
```

Open `http://127.0.0.1:7860/docs`.

## Docker

```bash
docker build -t mlops-fastapi-demo .
docker run --rm -p 7860:7860 mlops-fastapi-demo
```

Test:

```bash
python3 test_api.py
```
