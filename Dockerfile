# Gun-Smith Studio v111 — Fast Cloud Run Dockerfile (~15-25s cached builds)
FROM us-west1-docker.pkg.dev/gun-smith-studio/gss-repo/gss-base:latest

WORKDIR /app

ENV FASTEMBED_CACHE_PATH=/app/.fastembed_cache
RUN pip install --no-cache-dir "fastembed>=0.3.6" && \
    python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/app/.fastembed_cache'); TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/app/.fastembed_cache')"

COPY . .

EXPOSE 8080
CMD ["sh", "-c", "python server.py --host 0.0.0.0 --port ${PORT:-8080} --workers 2"]
