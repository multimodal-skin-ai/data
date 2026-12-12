"""Local research backend. No uploaded files or metadata are deliberately persisted."""
import json
import logging
import os
import warnings
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .predictor import Predictor

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000
SYMPTOMS = set("bleeding increasing_size darkening itching burning pain no_relevant_experience".split())
BODY = set("head_or_neck torso_front torso_back arm palm back_of_hand leg foot_top_or_side foot_sole buttocks genitalia_or_groin other".split())
TEXTURES = set("textures_flat textures_fluid_filled textures_raised_or_bumpy textures_rough_or_flaky".split())
DURATIONS = set("ONE_DAY LESS_THAN_ONE_WEEK ONE_TO_FOUR_WEEKS ONE_TO_THREE_MONTHS THREE_TO_TWELVE_MONTHS MORE_THAN_ONE_YEAR MORE_THAN_FIVE_YEARS SINCE_CHILDHOOD UNKNOWN".split())


def parse_list(raw, allowed, name, required):
    try:
        values = json.loads(raw)
    except (ValueError, TypeError):
        raise HTTPException(422, f"{name}: JSON 배열이 필요합니다.")
    if not isinstance(values, list) or any(not isinstance(v, str) or v not in allowed for v in values):
        raise HTTPException(422, f"{name}: 허용되지 않은 값입니다.")
    if len(set(values)) != len(values) or (required and not values):
        raise HTTPException(422, f"{name}: 선택값을 확인해 주세요.")
    return values


def decode_image(data, content_type):
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "10MB 이하 이미지가 필요합니다.")
    if content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(415, "JPG 또는 PNG 이미지만 가능합니다.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as src:
                expected = {"image/jpeg": "JPEG", "image/png": "PNG"}[content_type]
                if src.format != expected:
                    raise HTTPException(415, "이미지 파일 형식이 일치하지 않습니다.")
                if src.width * src.height > MAX_PIXELS:
                    raise HTTPException(413, "이미지 해상도가 너무 큽니다.")
                src.load()
                return ImageOps.exif_transpose(src).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "이미지 해상도가 너무 큽니다.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(422, "손상되었거나 읽을 수 없는 이미지입니다.")


def create_app(predictor_factory=Predictor):
    @asynccontextmanager
    async def lifespan(app):
        # Fail closed: no fake predictions when weights or dependencies are missing.
        app.state.predictor = await run_in_threadpool(predictor_factory)
        yield
        app.state.predictor = None

    app = FastAPI(title="RESKUE research API", version="0.1.0", lifespan=lifespan)
    origins = os.getenv("RESKUE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in origins if x.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/health")
    def health():
        p = app.state.predictor
        return {"status": "ok", "model": p.kind, "metadataUsed": p.kind == "c24",
                "numClasses": len(p.class_names)}

    @app.post("/predict")
    async def predict(image: UploadFile = File(...), symptoms: str = Form(...),
                      bodyParts: str = Form(...), textures: str = Form("[]"),
                      duration: str = Form(...)):
        try:
            s = parse_list(symptoms, SYMPTOMS, "symptoms", True)
            b = parse_list(bodyParts, BODY, "bodyParts", True)
            t = parse_list(textures, TEXTURES, "textures", False)
            if "no_relevant_experience" in s and len(s) != 1:
                raise HTTPException(422, "해당 증상 없음은 단독으로 선택해 주세요.")
            if duration not in DURATIONS:
                raise HTTPException(422, "지속 기간을 확인해 주세요.")
            data = await image.read(MAX_BYTES + 1)
            rgb = await run_in_threadpool(decode_image, data, image.content_type)
            try:
                return await run_in_threadpool(app.state.predictor.predict, rgb,
                                               {"symptoms": s, "bodyParts": b, "textures": t, "duration": duration})
            except Exception as exc:
                logging.getLogger(__name__).error("Inference failed (%s)", type(exc).__name__)
                raise HTTPException(503, "모델 분석에 실패했습니다. 서버 상태를 확인해 주세요.") from None
        finally:
            await image.close()

    return app


app = create_app()
