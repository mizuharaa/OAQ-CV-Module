"""Optional HTTP inference service used by Grafana k6 latency tests."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from starlette.concurrency import run_in_threadpool

from oaq_state_detection.pipeline import BoardStatePipeline


def create_app(config_path: str | Path = "configs/inference.yaml") -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.pipeline = BoardStatePipeline.from_config_file(
            application.state.config_path
        )
        yield

    app = FastAPI(title="OAQ CV inference", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = None
    app.state.inference_lock = asyncio.Lock()
    app.state.config_path = str(config_path)

    @app.get("/health")
    async def health() -> dict:
        pipeline = app.state.pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="model_not_loaded")
        return {
            "status": "ready",
            "weights": str(pipeline.detector.weights_path),
            "using_custom_fallback": pipeline.detector.using_fallback,
        }

    @app.post("/v1/board-state")
    async def board_state(request: Request) -> dict:
        encoded = await request.body()
        if not encoded:
            raise HTTPException(status_code=400, detail="empty_image_body")
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="invalid_encoded_image")

        pipeline = app.state.pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="model_not_loaded")
        image_id = request.headers.get("x-image-id")
        try:
            # A single model instance is intentionally serialized. k6 measures
            # queueing as well as inference when concurrency exceeds capacity.
            async with app.state.inference_lock:
                return await run_in_threadpool(
                    pipeline.run,
                    image,
                    frame_id=image_id,
                )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app(os.environ.get("OAQ_INFERENCE_CONFIG", "configs/inference.yaml"))
