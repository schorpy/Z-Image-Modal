from io import BytesIO
from pathlib import Path
from typing import Optional
import uuid
import random
import os
import boto3
from botocore.config import Config

import modal
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Image / environment
# ---------------------------------------------------------------------------

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .entrypoint([])
    .apt_install("git")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system --compile-bytecode "
        "fastapi uvicorn torch==2.7.1 boto3 requests "
        "--extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "uv pip install --system --compile-bytecode "
        "git+https://github.com/huggingface/diffusers "
        "git+https://github.com/Disty0/sdnq"
    )
    .env({"HF_HOME": "/cache"})
)

MODEL_NAME = "Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32"

CACHE_DIR = Path("/cache")

cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)

app = modal.App("z-image-turbo-fast-sdnq")

with image.imports():
    import torch
    import diffusers
    from sdnq.loader import apply_sdnq_options_to_model
    from fastapi import HTTPException


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    prompt: str
    width: int = 1024
    height: int = 1024
    steps: int = 9
    guidance_scale: float = 0.0
    seed: Optional[int] = None
    num_images: int = Field(default=1, ge=1, le=4)


class ImageResult(BaseModel):
    url: str
    object_key: str
    seed: int


class GenerateResponse(BaseModel):
    images: list[ImageResult]
    format: str


# ---------------------------------------------------------------------------
# R2 upload helper
# ---------------------------------------------------------------------------

def upload_to_r2(image_bytes: bytes, object_key: str) -> str:
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )
    s3.put_object(
        Bucket=os.environ["R2_BUCKET_NAME"],
        Key=object_key,
        Body=image_bytes,
        ContentType="image/png",
    )
    public_base = os.environ.get("R2_PUBLIC_URL", "").rstrip("/")
    return f"{public_base}/{object_key}"


# ---------------------------------------------------------------------------
# GPU model class + endpoint
# ---------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu="A10G",
    volumes={CACHE_DIR: cache_volume},
    scaledown_window=30,
    timeout=10 * 60,
    secrets=[modal.Secret.from_name("zimage-secret")],
)
class ZImageTurboModel:

    @modal.enter()
    def load_model(self):
        torch.set_float32_matmul_precision("high")
        self.pipe = diffusers.ZImagePipeline.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
            device_map="cuda",
            cache_dir=CACHE_DIR,
        )
        self.pipe.transformer = apply_sdnq_options_to_model(
            self.pipe.transformer, use_quantized_matmul=True
        )
        self.pipe.text_encoder = apply_sdnq_options_to_model(
            self.pipe.text_encoder, use_quantized_matmul=True
        )

    def _run_inference(self, req: GenerateRequest) -> GenerateResponse:
        def snap(w, h, divisor=16, min_size=256):
            aspect = w / h
            for offset in range(0, max(w, 1000), divisor):
                for tw in [w + offset, w - offset]:
                    if tw < min_size or tw % divisor != 0:
                        continue
                    th = round(tw / aspect)
                    if th >= min_size and th % divisor == 0:
                        return int(tw), int(th)
            return (w // divisor) * divisor, (h // divisor) * divisor

        width, height = snap(req.width, req.height)
        base_seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
        generator = torch.manual_seed(base_seed)

        raw_images = self.pipe(
            prompt=req.prompt,
            height=height,
            width=width,
            num_inference_steps=req.steps,
            guidance_scale=req.guidance_scale,
            generator=generator,
            num_images_per_prompt=req.num_images,
        ).images

        results = []
        for image in raw_images:
            buf = BytesIO()
            image.save(buf, format="PNG")
            object_key = f"generated/{uuid.uuid4()}.png"
            url = upload_to_r2(buf.getvalue(), object_key)
            results.append(ImageResult(url=url, object_key=object_key, seed=base_seed))

        return GenerateResponse(images=results, format="png")

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def generate(self, req: GenerateRequest) -> GenerateResponse:
        if not req.prompt:
            raise HTTPException(status_code=400, detail="'prompt' is required")
        return self._run_inference(req)


# ---------------------------------------------------------------------------
# Local entrypoint for testing
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    import requests as req_lib

    server = ZImageTurboModel()
    endpoint_url = server.generate.get_web_url()
    print(f"Endpoint: {endpoint_url}")

    payload = GenerateRequest(
        prompt="a photorealistic cat sitting on a windowsill, golden hour lighting",
        width=1024,
        height=1024,
        steps=9,
        num_images=2,
    )

    resp = req_lib.post(endpoint_url, json=payload.model_dump())
    resp.raise_for_status()
    result = GenerateResponse(**resp.json())
    for img in result.images:
        print(f"Image URL : {img.url}  (seed: {img.seed})")