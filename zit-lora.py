from io import BytesIO
from pathlib import Path
from typing import Optional
import base64
import uuid
import random
import os
import boto3
from botocore.config import Config

import modal
from pydantic import BaseModel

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
        "fastapi uvicorn torch==2.7.1 boto3 requests peft safetensors "
        "--extra-index-url https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        "uv pip install --system --compile-bytecode "
        "git+https://github.com/huggingface/diffusers "
        "git+https://github.com/Disty0/sdnq"
    )
    .env({
        "HF_HOME": "/cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

MODEL_NAME = "Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32"

CACHE_DIR = Path("/cache")
LORA_DIR  = Path("/loras")

cache_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
lora_volume  = modal.Volume.from_name("lora-cache",   create_if_missing=True)

app = modal.App("z-image-turbo-fast-sdnq")

with image.imports():
    import torch
    import diffusers
    from sdnq.loader import apply_sdnq_options_to_model
    from fastapi import HTTPException


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class LoraSpec(BaseModel):
    """
    Identify a LoRA by its path inside the lora-cache volume.
    The volume is mounted at /loras, and LoRA files live under /loras/loras/.

    Example:
      { "id_or_url": "/loras/loras/my-lora.safetensors", "weight": 0.8 }

    Upload a LoRA with:
      modal volume put lora-cache <local-file.safetensors> loras/<file.safetensors>
    """
    id_or_url: str   # kept as id_or_url for API compatibility; only local paths supported
    weight: float = 1.0


class GenerateRequest(BaseModel):
    prompt: str
    width: int = 1024
    height: int = 1024
    steps: int = 9
    guidance_scale: float = 0.0
    seed: Optional[int] = None
    loras: Optional[list[LoraSpec]] = None


class GenerateResponse(BaseModel):
    url: str
    object_key: str
    format: str
    seed: int
    loras_used: list[str] = []  # filenames of loaded LoRAs; empty = no LoRA applied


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
# LoRA path resolver (local volume only)
# ---------------------------------------------------------------------------

def get_lora_path(id_or_url: str) -> Path:
    """
    Resolve a LoRA path inside the mounted lora-cache volume.

    The volume is mounted at /loras. Files uploaded via:
      modal volume put lora-cache <file.safetensors> loras/<file.safetensors>
    are accessible at /loras/loras/<file.safetensors>.

    Accepted path formats:
      /loras/loras/my-lora.safetensors   (full absolute path)
      loras/my-lora.safetensors          (relative — /loras/ prepended)
      my-lora.safetensors                (filename only — /loras/loras/ prepended)
    """
    path = Path(id_or_url)

    if path.is_absolute():
        lora_path = path
    elif id_or_url.startswith("loras/"):
        lora_path = LORA_DIR / path
    else:
        # bare filename → place it in /loras/loras/
        lora_path = LORA_DIR / "loras" / path.name

    if not lora_path.exists():
        raise ValueError(
            f"LoRA not found at {lora_path}. "
            f"Upload it with: modal volume put lora-cache <file.safetensors> loras/<file.safetensors>"
        )

    print(f"[LoRA] Resolved: {lora_path}")
    return lora_path


# ---------------------------------------------------------------------------
# GPU model class + endpoint
# ---------------------------------------------------------------------------

@app.cls(
    image=image,
    gpu="L40s",
    volumes={CACHE_DIR: cache_volume, LORA_DIR: lora_volume},
    scaledown_window=120,
    timeout=10 * 60,
    secrets=[modal.Secret.from_name("zimage-secret")],
)
class ZImageTurboLoraModel:

    @modal.enter()
    def load_model(self):
        import torch
        torch.set_float32_matmul_precision("high")

        print("[Startup] Loading Z-Image-Turbo BF16...")

        self.pipe = diffusers.ZImagePipeline.from_pretrained(
            "Tongyi-MAI/Z-Image-Turbo",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=False,
            cache_dir=CACHE_DIR,
        )
        self.pipe.to("cuda")

        print("[Startup] Base model ready.")

    # -----------------------------------------------------------------------

    def _run_inference(self, req: GenerateRequest) -> GenerateResponse:
        import torch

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

        resolved_seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
        generator = torch.manual_seed(resolved_seed)

        loras_used = []

        # -------------------------------------------------------------------
        # Load LoRAs
        # -------------------------------------------------------------------

        if req.loras:
            lora_volume.reload()

            for i, lora in enumerate(req.loras):
                adapter_name = f"lora_{i}"
                lora_path = get_lora_path(lora.id_or_url)

                self.pipe.load_lora_weights(
                    str(lora_path),
                    adapter_name=adapter_name,
                )
                loras_used.append(lora_path.name)
                print(f"[LoRA] Loaded {lora_path.name} weight={lora.weight}")

            self.pipe.set_adapters(
                [f"lora_{i}" for i in range(len(req.loras))],
                adapter_weights=[l.weight for l in req.loras],
            )

        # -------------------------------------------------------------------
        # Inference
        # -------------------------------------------------------------------

        try:
            image = self.pipe(
                prompt=req.prompt,
                height=height,
                width=width,
                num_inference_steps=req.steps,
                guidance_scale=req.guidance_scale,
                generator=generator,
            ).images[0]

        finally:
            if req.loras:
                self.pipe.unload_lora_weights()
                torch.cuda.empty_cache()

        # -------------------------------------------------------------------
        # Upload
        # -------------------------------------------------------------------

        buf = BytesIO()
        image.save(buf, format="PNG")
        image_bytes = buf.getvalue()

        object_key = f"generated/{uuid.uuid4()}.png"
        url = upload_to_r2(image_bytes, object_key)

        return GenerateResponse(
            url=url,
            object_key=object_key,
            format="png",
            seed=resolved_seed,
            loras_used=loras_used,
        )

    # -----------------------------------------------------------------------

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

    server = ZImageTurboLoraModel()
    endpoint_url = server.generate.get_web_url()
    print(f"Endpoint: {endpoint_url}")

    payload = GenerateRequest(
        prompt="a photorealistic cat sitting on a windowsill, golden hour lighting",
        width=1024,
        height=1024,
        steps=9,
        seed=42,
    )

    resp = req_lib.post(endpoint_url, json=payload.model_dump())
    resp.raise_for_status()
    result = GenerateResponse(**resp.json())
    print(f"Image URL  : {result.url}")
    print(f"Seed       : {result.seed}")
    print(f"LoRAs used : {result.loras_used or 'none'}")