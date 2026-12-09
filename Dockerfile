FROM node:24.19.0-bookworm-slim@sha256:a9f5f7c91a432850b2a8a7797adf5eadb6c733ceed61167806cee7ea7fbc29df AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src ./src
COPY frontend/public ./public
RUN npm run build

FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db AS dependencies
WORKDIR /src
COPY requirements.txt requirements-baselines.txt requirements-graph.txt requirements-graph-linux.txt requirements-app.txt ./
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --only-binary=:all: --no-deps -r requirements-graph-linux.txt && \
    pip install --no-cache-dir --only-binary=:all: -r requirements-app.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-build-isolation --no-deps . && pip check && \
    python -c "import torch; assert torch.version.cuda is None and torch.version.hip is None"

FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db
ENV PATH="/opt/venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libxrender1 libxext6 libexpat1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=frontend /src/dist ./site
RUN mkdir /serving
USER 10001:10001
RUN python -c "import torch, xgboost; from molprop.serving import depict, parse_structure; assert torch.version.cuda is None and depict(parse_structure('CCO')[1])"
EXPOSE 8000
CMD ["python", "-m", "molprop.app", "--host", "0.0.0.0", "--port", "8000", "--bundle", "/serving", "--frontend", "/app/site"]
