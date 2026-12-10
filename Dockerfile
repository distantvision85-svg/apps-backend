# Gun-Smith Studio v111 — Fast Cloud Run Dockerfile (~15-25s builds)
FROM us-west1-docker.pkg.dev/gun-smith-studio/gss-repo/gss-base:latest

WORKDIR /app
COPY . .

EXPOSE 8080
CMD ["sh", "-c", "python server.py --host 0.0.0.0 --port ${PORT:-8080} --workers 2"]
