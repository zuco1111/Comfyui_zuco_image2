from __future__ import annotations

import base64
import json
import ssl
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import aiohttp
import numpy as np
import torch
from PIL import Image
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

try:
    import certifi
except ImportError:
    certifi = None


MODEL = "gpt-image-2"
DEFAULT_BASE_URL = "https://api.zuco.ai/v1"
MAX_REFERENCE_PIXELS = 2048 * 2048
SYSTEM_CA_FILE = Path("/etc/ssl/cert.pem")
REQUEST_TIMEOUT_SECONDS = 600


def _normalize_base_url(base_url: str) -> str:
    base_url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if not base_url:
        raise ValueError("Base URL is required.")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return base_url


def _api_url(path: str) -> str:
    base_url = _normalize_base_url(DEFAULT_BASE_URL)
    return f"{base_url}/{path.lstrip('/')}"


def _ssl_contexts() -> Iterable[ssl.SSLContext]:
    certifi_path = certifi.where() if certifi is not None else None
    if certifi_path and Path(certifi_path).exists():
        yield ssl.create_default_context(cafile=certifi_path)
    if SYSTEM_CA_FILE.exists():
        yield ssl.create_default_context(cafile=str(SYSTEM_CA_FILE))
    yield ssl.create_default_context()


def _validate_api_key(api_key: str) -> str:
    api_key = (api_key or "").strip()
    if not api_key:
        raise ValueError("Zuco API Key is required.")
    return api_key


def _validate_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Prompt is required.")
    return prompt


def _clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if value is not None}


def _resolve_size(width: int, height: int) -> str:
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"Width and height must be multiples of 16, got {width}x{height}.")
    if max(width, height) > 3840:
        raise ValueError(f"Resolution max edge must be <= 3840, got {width}x{height}.")

    ratio = max(width, height) / min(width, height)
    if ratio > 3:
        raise ValueError(f"Resolution aspect ratio must not exceed 3:1, got {width}x{height}.")

    total_pixels = width * height
    if not 655_360 <= total_pixels <= 8_294_400:
        raise ValueError(
            f"Custom resolution total pixels must be between 655,360 and 8,294,400, got {total_pixels}."
        )

    return f"{width}x{height}"


def _tensor_to_pil(image: torch.Tensor) -> Image.Image:
    image = image.detach().cpu()
    if image.ndim == 4:
        image = image[0]
    array = image.numpy()
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def _resize_to_limit(pil_image: Image.Image, max_pixels: int = MAX_REFERENCE_PIXELS) -> Image.Image:
    width, height = pil_image.size
    pixels = width * height
    if pixels <= max_pixels:
        return pil_image

    scale = (max_pixels / pixels) ** 0.5
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)


def _pil_to_png_bytes(pil_image: Image.Image) -> BytesIO:
    image_bytes = BytesIO()
    pil_image.save(image_bytes, format="PNG")
    image_bytes.seek(0)
    return image_bytes


def _image_tensor_to_png_bytes(image: torch.Tensor) -> BytesIO:
    pil_image = _tensor_to_pil(image).convert("RGB")
    pil_image = _resize_to_limit(pil_image)
    return _pil_to_png_bytes(pil_image)


def _mask_tensor_to_png_bytes(mask: torch.Tensor) -> BytesIO:
    mask = mask.detach().cpu()
    if mask.ndim == 3:
        mask = mask[0]

    alpha = 1.0 - mask.numpy()
    alpha = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    pil_mask = Image.fromarray(rgba)
    pil_mask = _resize_to_limit(pil_mask)
    return _pil_to_png_bytes(pil_mask)


def _decode_image_payload(data: dict[str, Any]) -> torch.Tensor:
    if data.get("b64_json"):
        image_bytes = BytesIO(base64.b64decode(data["b64_json"]))
    else:
        raise ValueError("Image response did not contain base64 image data.")

    image = Image.open(image_bytes).convert("RGBA")
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array)


async def _download_image_url(session: aiohttp.ClientSession, url: str) -> torch.Tensor:
    async with session.get(url) as response:
        response.raise_for_status()
        image_bytes = BytesIO(await response.read())
    image = Image.open(image_bytes).convert("RGBA")
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array)


async def _response_to_images(session: aiohttp.ClientSession, payload: dict[str, Any]) -> torch.Tensor:
    data = payload.get("data") or []
    if not data:
        raise ValueError("Zuco Image API returned no images.")

    tensors: list[torch.Tensor] = []
    for image_data in data:
        if image_data.get("b64_json"):
            tensors.append(_decode_image_payload(image_data))
        elif image_data.get("url"):
            tensors.append(await _download_image_url(session, image_data["url"]))
        else:
            raise ValueError("Image response item did not contain b64_json or url.")

    return torch.stack(tensors, dim=0)


async def _extract_error(response: aiohttp.ClientResponse) -> str:
    text = await response.text()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text[:1000] if text else response.reason

    error = payload.get("error")
    if isinstance(error, dict):
        return error.get("message") or json.dumps(error, ensure_ascii=False)
    if isinstance(error, str):
        return error
    return json.dumps(payload, ensure_ascii=False)[:1000]


def _connection_error_message(exc: BaseException) -> str:
    return (
        f"Could not connect to Zuco Image API at {_normalize_base_url(DEFAULT_BASE_URL)}. "
        "Check that the network can reach the API from the machine running ComfyUI. "
        f"Original error: {exc}"
    )


async def _post_json(
    api_key: str,
    payload: dict[str, Any],
) -> torch.Tensor:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    last_error: BaseException | None = None
    try:
        for ssl_context in _ssl_contexts():
            try:
                async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
                    async with session.post(
                        _api_url("/images/generations"),
                        json=payload,
                        ssl=ssl_context,
                    ) as response:
                        if response.status >= 400:
                            raise RuntimeError(
                                f"Zuco Image API error ({response.status}): {await _extract_error(response)}"
                            )
                        data = await response.json(content_type=None)
                    return await _response_to_images(session, data)
            except aiohttp.ClientConnectorCertificateError as exc:
                last_error = exc
                continue
    except (aiohttp.ClientConnectorError, aiohttp.ClientOSError, aiohttp.ServerDisconnectedError) as exc:
        last_error = exc
    raise RuntimeError(_connection_error_message(last_error or RuntimeError("Unknown connection error")))


async def _post_multipart(
    api_key: str,
    form: aiohttp.FormData,
) -> torch.Tensor:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS, sock_read=REQUEST_TIMEOUT_SECONDS)
    last_error: BaseException | None = None
    try:
        for ssl_context in _ssl_contexts():
            try:
                async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
                    async with session.post(
                        _api_url("/images/edits"),
                        data=form,
                        ssl=ssl_context,
                    ) as response:
                        if response.status >= 400:
                            raise RuntimeError(
                                f"Zuco Image API error ({response.status}): {await _extract_error(response)}"
                            )
                        data = await response.json(content_type=None)
                    return await _response_to_images(session, data)
            except aiohttp.ClientConnectorCertificateError as exc:
                last_error = exc
                continue
    except (aiohttp.ClientConnectorError, aiohttp.ClientOSError, aiohttp.ServerDisconnectedError) as exc:
        last_error = exc
    raise RuntimeError(_connection_error_message(last_error or RuntimeError("Unknown connection error")))


def _shared_inputs() -> list[io.Input]:
    return [
        io.String.Input(
            "api_key",
            display_name="API Key",
            multiline=False,
            default="",
            placeholder="sk-...",
            tooltip="Zuco API Key. The plugin sends it as a Bearer token and does not write it to disk.",
        ),
        io.String.Input(
            "prompt",
            display_name="Prompt",
            default="",
            multiline=True,
            tooltip="Describe the image to generate.",
        ),
        io.Int.Input(
            "width",
            default=1024,
            min=256,
            max=3840,
            step=16,
            display_mode=io.NumberDisplay.number,
            tooltip="Output image width. Must be a multiple of 16.",
        ),
        io.Int.Input(
            "height",
            default=1024,
            min=256,
            max=3840,
            step=16,
            display_mode=io.NumberDisplay.number,
            tooltip="Output image height. Must be a multiple of 16.",
        ),
        io.Combo.Input(
            "output_format",
            default="png",
            options=["png", "jpeg", "webp"],
            tooltip="Output image format returned by the API.",
        ),
    ]


class ZucoImage2TextToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ZucoImage2TextToImage",
            display_name="Zuco Image2 Text to Image",
            category="Zuco/Image",
            description=f"Generate images with OpenAI gpt-image-2 through {DEFAULT_BASE_URL}.",
            inputs=_shared_inputs(),
            outputs=[io.Image.Output()],
        )

    @classmethod
    async def execute(
        cls,
        api_key: str,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        output_format: str = "png",
        **_ignored: Any,
    ) -> io.NodeOutput:
        payload = {
            "model": MODEL,
            "prompt": _validate_prompt(prompt),
            "size": _resolve_size(width, height),
            "output_format": output_format,
        }

        image = await _post_json(
            _validate_api_key(api_key),
            _clean_payload(payload),
        )
        return io.NodeOutput(image)


class ZucoImage2ImageToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ZucoImage2ImageToImage",
            display_name="Zuco Image2 Image to Image",
            category="Zuco/Image",
            description=f"Edit or re-generate from reference images with OpenAI gpt-image-2 through {DEFAULT_BASE_URL}.",
            inputs=[
                io.Image.Input(
                    "image",
                    display_name="Image",
                    tooltip="Reference image or image batch for image-to-image generation.",
                ),
                *_shared_inputs(),
                io.Mask.Input(
                    "mask",
                    display_name="Mask",
                    optional=True,
                    tooltip="Optional inpainting mask. White areas will be changed. Requires a single input image.",
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    async def execute(
        cls,
        image: torch.Tensor,
        api_key: str,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        output_format: str = "png",
        mask: torch.Tensor | None = None,
        **_ignored: Any,
    ) -> io.NodeOutput:
        if mask is not None and image.shape[0] != 1:
            raise ValueError("Mask can only be used with a single input image.")
        if mask is not None and mask.shape[1:] != image.shape[1:-1]:
            raise ValueError("Mask and image must have the same width and height.")

        form = aiohttp.FormData(default_to_multipart=True)
        form.add_field("model", MODEL)
        form.add_field("prompt", _validate_prompt(prompt))
        form.add_field("size", _resolve_size(width, height))
        form.add_field("output_format", output_format)

        batch_size = image.shape[0]
        for index in range(batch_size):
            image_bytes = _image_tensor_to_png_bytes(image[index : index + 1])
            field_name = "image" if batch_size == 1 else "image[]"
            form.add_field(
                field_name,
                image_bytes,
                filename=f"image_{index}.png",
                content_type="image/png",
            )

        if mask is not None:
            form.add_field(
                "mask",
                _mask_tensor_to_png_bytes(mask),
                filename="mask.png",
                content_type="image/png",
            )

        output = await _post_multipart(_validate_api_key(api_key), form)
        return io.NodeOutput(output)


class ZucoImage2Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            ZucoImage2TextToImage,
            ZucoImage2ImageToImage,
        ]


async def comfy_entrypoint() -> ZucoImage2Extension:
    return ZucoImage2Extension()
