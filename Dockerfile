# Apps Backend — Fast Cloud Run Dockerfile (~15-25s cached builds)
# Extends the prebuilt gss-base image (OpenCASCADE/build123d, OpenCV, trimesh, manifold3d)
# and bakes FastEmbed ONNX models into /app/.fastembed_cache to eliminate cold-start downloads.
FROM us-west1-docker.pkg.dev/gun-smith-studio/gss-repo/gss-base:latest

WORKDIR /app

# Pre-download embedding (bge-small-en-v1.5) and reranker (ms-marco-MiniLM-L-6-v2) ONNX weights.
ENV FASTEMBED_CACHE_PATH=/app/.fastembed_cache
RUN pip install --no-cache-dir "fastembed>=0.3.6" && \
    python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/app/.fastembed_cache'); TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/app/.fastembed_cache')"

COPY . .

EXPOSE 8080
# Bind to 0.0.0.0:$PORT as required by Cloud Run with 2 process-pool workers for CAD/CV jobs.
CMD ["sh", "-c", "python server.py --host 0.0.0.0 --port ${PORT:-8080} --workers 2"]
