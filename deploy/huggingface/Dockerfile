# Hugging Face Space (Docker SDK) for the real-time app. CPU only (free tier).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements-space.txt .
RUN pip install --no-cache-dir --user torch==2.11.0 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements-space.txt

COPY --chown=user . .

EXPOSE 7860
CMD ["python", "-m", "app.server", "--host", "0.0.0.0", "--port", "7860"]
