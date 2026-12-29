FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first to avoid downloading multi-GB CUDA wheels
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

ENV GDRIVE_AUTH_MODE=mock
ENV EMBED_PROVIDER=sentence_transformers
ENV LLM_PROVIDER=ollama

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
