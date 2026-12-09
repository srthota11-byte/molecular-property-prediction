"""Local, same-origin FastAPI entry point for the frozen CPU predictor."""

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .serving import MAX_ATOMS, MAX_CSV_BYTES, MAX_ROWS, MAX_SMILES, CpuModels, InputError, Service, select_models
from .serving_bundle import DEFAULT, MODELS


async def limited_body(request, maximum):
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError as error:
            raise InputError("invalid_request", "Malformed Content-Length.", 400) from error
        if size < 0:
            raise InputError("invalid_request", "Malformed Content-Length.", 400)
        if size > maximum:
            raise InputError("upload_too_large", f"Request exceeds {maximum // 1024} KiB.", 413)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > maximum:
            raise InputError("upload_too_large", f"Request exceeds {maximum // 1024} KiB.", 413)
        body.extend(chunk)
    return bytes(body)


def create_app(bundle, frontend=None, predictor_factory=CpuModels):
    @asynccontextmanager
    async def lifespan(app):
        predictor = await run_in_threadpool(predictor_factory, Path(bundle))
        app.state.service = Service(predictor)
        yield

    app = FastAPI(title="MolProp Studio", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(InputError)
    async def invalid_input(_request, error):
        return JSONResponse({"error": {"code": error.code, "message": str(error)}}, status_code=error.status)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "device": "cpu"}

    @app.get("/api/ready")
    def ready():
        return {"status": "ready", "models": len(MODELS)}

    @app.get("/api/models")
    def models():
        return {"default": DEFAULT, "models": [{"id": key, **values} for key, values in MODELS.items()],
                "limits": {"smiles_characters": MAX_SMILES, "atoms": MAX_ATOMS, "csv_bytes": MAX_CSV_BYTES, "csv_rows": MAX_ROWS}}

    @app.get("/api/benchmark")
    @app.get("/benchmark-public.json")
    def benchmark(request: Request):
        return request.app.state.service.predictor.benchmark

    @app.post("/api/predict")
    async def single(request: Request):
        raw = await limited_body(request, 32 * 1024)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError, RecursionError) as error:
            raise InputError("invalid_request", "Supply a JSON object with a smiles field.", 400) from error
        if not isinstance(body, dict):
            raise InputError("invalid_request", "Supply a JSON object with a smiles field.", 400)
        chosen = select_models(body.get("models"))
        return await run_in_threadpool(request.app.state.service.single, body.get("smiles"), chosen)

    @app.post("/api/batch")
    async def batch(request: Request):
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "text/csv":
            raise InputError("invalid_csv", "Send the UTF-8 file as a text/csv request body.", 415)
        selected = request.query_params.getlist("model")
        chosen = select_models(selected or None)
        raw = await limited_body(request, MAX_CSV_BYTES)
        return await run_in_threadpool(request.app.state.service.batch, raw, chosen)

    if frontend is not None:
        directory = Path(frontend)
        if not (directory / "index.html").is_file():
            raise ValueError("Build the frontend before starting production")
        app.mount("/assets", StaticFiles(directory=directory / "assets"), name="frontend-assets")

        @app.get("/")
        def index():
            return FileResponse(directory / "index.html")

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    args = parser.parse_args()
    uvicorn.run(create_app(args.bundle, args.frontend), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
