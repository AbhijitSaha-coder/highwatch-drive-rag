FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV GDRIVE_AUTH_MODE=mock
ENV EMBED_PROVIDER=sentence_transformers
ENV LLM_PROVIDER=ollama

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
