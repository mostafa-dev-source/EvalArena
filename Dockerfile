FROM python:3.13-slim AS wheels
WORKDIR /build
RUN python -m venv /opt/evalarena
ENV PATH="/opt/evalarena/bin:${PATH}" PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements-runtime.txt requirements-database.txt requirements-agents.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade "pip>=26.3,<27" \
    && pip install --no-deps --report /opt/evalarena/torch-install.json \
        --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3" \
    && pip install -r requirements-runtime.txt \
    && if [ "$(uname -m)" = x86_64 ]; then \
         echo 'torchao==0.18.0 --hash=sha256:6540b148e40ba81cbd4de86392225a076a1591146e9cebb099b3b234ba9feebe' \
           | python -m pip install --no-cache-dir --only-binary=:all: --require-hashes -r /dev/stdin \
         && python -c 'from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_; Int8DynamicActivationInt8WeightConfig(version=2, set_inductor_config=False)'; \
       fi \
    && pip check

FROM python:3.13-slim
ENV PATH="/opt/evalarena/bin:${PATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 HF_HOME=/app/model-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN apt-get update && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 evalarena && useradd --uid 10001 --gid evalarena --create-home evalarena \
    && mkdir -p /app/checkpoints/fine_tuned /app/experiments /app/model-cache \
    && chown -R evalarena:evalarena /app
WORKDIR /app
COPY --from=wheels /opt/evalarena /opt/evalarena
COPY --chown=evalarena:evalarena evalarena/ evalarena/
COPY --chown=evalarena:evalarena alembic/ alembic/
COPY --chown=evalarena:evalarena alembic.ini .
COPY --chown=evalarena:evalarena scripts/ scripts/
COPY --chown=evalarena:evalarena datasets/ datasets/
COPY --chown=evalarena:evalarena documents/*.txt documents/
USER evalarena
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "evalarena.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
