FROM ghcr.io/jim60105/whisperx:no_model@sha256:9bc74e954106cba3b76f7cfa2312736390a5f4260ab3cbf7a325919b4cff7363

USER root

# Pin opentelemetry-api to the base image's version: newer FastAPI releases would
# upgrade it out of step with the bundled opentelemetry-sdk and break pyannote.
RUN /venv/bin/python3 -m ensurepip && \
    /venv/bin/python3 -c "from importlib.metadata import version; print('opentelemetry-api==' + version('opentelemetry-api'))" > /tmp/constraints.txt && \
    /venv/bin/python3 -m pip install --no-cache-dir -c /tmp/constraints.txt fastapi uvicorn python-multipart srt webvtt-py && \
    /venv/bin/python3 -m pip uninstall -y pip && \
    rm /tmp/constraints.txt

# whisperx imports lazily, so fail the build here rather than on the first request.
RUN /venv/bin/python3 -c "import whisperx.asr, whisperx.alignment, whisperx.diarize, fastapi"

RUN python3 -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab

COPY app.py /whisperx/app.py

EXPOSE 8000

ENV PATH="/venv/bin:${PATH}"
ENV XDG_CACHE_HOME=/.cache
ENV HUGGINGFACE_HUB_CACHE=/.cache/huggingface/hub
ENV HF_HOME=/.cache/huggingface
ENV TORCH_HOME=/.cache/torch

WORKDIR /whisperx
ENTRYPOINT ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
