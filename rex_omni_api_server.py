#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rex-Omni OpenAI-Compatible API Server

启动方式:
    python rex_omni_api_server.py --model_path IDEA-Research/Rex-Omni --port 8000

API端点:
    POST /v1/chat/completions   - OpenAI兼容（返回文本）
    POST /v1/detect             - 检测专用（返回结构化JSON含bbox坐标）
    GET  /v1/models             - 模型列表
    GET  /health                - 健康检查
"""

import argparse
import base64
import io
import re
import time
import uuid
from typing import List, Optional, Dict, Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image

import torch
from rex_omni import RexOmniWrapper, TaskType


# ========== Request/Response Models ==========

class ChatMessage(BaseModel):
    role: str
    content: Any  # str or list[dict] (OpenAI vision format)


class ChatCompletionRequest(BaseModel):
    model: str = "rex-omni"
    messages: List[ChatMessage]
    max_tokens: int = 1024
    temperature: float = 0.01
    top_p: float = 0.05


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: UsageInfo


# Detection-specific
class DetectionRequest(BaseModel):
    image: str = Field(..., description="base64编码图片")
    task: str = Field("detection", description="任务类型: detection, pointing, keypoint, ocr_box, ocr_polygon, visual_prompting")
    categories: str = Field("person, car", description="检测类别,逗号分隔")
    keypoint_type: Optional[str] = Field(None, description="关键点类型: person, hand, animal")
    visual_prompt_boxes: Optional[List[List[float]]] = Field(None, description="视觉提示框 [[x1,y1,x2,y2], ...]")
    max_tokens: int = 1024
    temperature: float = 0.01


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    label: str
    bbox: Optional[BBox] = None
    points: Optional[List[List[float]]] = None  # for pointing task
    confidence: Optional[float] = None
    keypoint_data: Optional[Dict] = None  # for keypoint task


class DetectionResponse(BaseModel):
    id: str
    object: str = "detection.result"
    created: int
    model: str
    task: str
    image_width: int
    image_height: int
    detections: List[Detection]
    raw_output: str


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str


class ModelsResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo]


# ========== Task Mapping ==========
TASK_MAP = {
    "detection": "detection",
    "pointing": "pointing",
    "visual_prompting": "visual_prompting",
    "keypoint": "keypoint",
    "ocr_box": "ocr_box",
    "ocr_polygon": "ocr_polygon",
}


# ========== Raw Output Parser ==========
def parse_raw_output_to_detections(
    raw_output: str,
    img_width: int,
    img_height: int,
    predictions_raw: Any,
) -> List[Detection]:
    """
    从模型原始输出解析检测结果
    
    实际格式:
    <|object_ref_start|>label<|object_ref_end|><|box_start|><x1><y1><x2><y2>,<x1><y1><x2><y2>,...<|box_end|>
    
    坐标是 0-1000 归一化,需要转换为像素坐标
    """
    detections = []
    
    if not raw_output:
        return detections
    
    # Step 1: 提取 label 和 box_content
    # 格式: <|object_ref_start|>label<|object_ref_end|><|box_start|>...<|box_end|>
    ref_pattern = re.compile(
        r'<\|object_ref_start\|>(.*?)<\|object_ref_end\|>'
        r'<\|box_start\|>(.*?)<\|box_end\|>'
    )
    
    for match in ref_pattern.finditer(raw_output):
        label = match.group(1).strip()
        box_content = match.group(2).strip()
        
        # Step 2: 解析 box_content
        # 格式: <x1><y1><x2><y2>,<x1><y1><x2><y2>,...
        # 多个bbox用逗号分隔
        
        # 按逗号分割多个bbox
        bbox_strs = box_content.split(',')
        
        for bbox_str in bbox_strs:
            # 从 <数字> 格式提取所有数字
            numbers = re.findall(r'<(\d+)>', bbox_str)
            
            if len(numbers) == 4:
                x1_norm = int(numbers[0])
                y1_norm = int(numbers[1])
                x2_norm = int(numbers[2])
                y2_norm = int(numbers[3])
                
                # 0-1000 → pixel
                x1 = x1_norm / 1000.0 * img_width
                y1 = y1_norm / 1000.0 * img_height
                x2 = x2_norm / 1000.0 * img_width
                y2 = y2_norm / 1000.0 * img_height
                
                detections.append(Detection(
                    label=label,
                    bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                ))
    
    # Parse quad: <|object_ref_start|>label<|object_ref_end|><|quad_start|>...<|quad_end|>
    quad_pattern = re.compile(
        r'<\|object_ref_start\|>(.*?)<\|object_ref_end\|>'
        r'<\|quad_start\|>(.*?)<\|quad_end\|>'
    )
    
    for match in quad_pattern.finditer(raw_output):
        label = match.group(1).strip()
        quad_content = match.group(2).strip()
        
        numbers = re.findall(r'<(\d+)>', quad_content)
        
        if len(numbers) == 8:  # 4 points, each (x,y)
            points_norm = []
            for i in range(4):
                px = int(numbers[i * 2])
                py = int(numbers[i * 2 + 1])
                points_norm.append((px, py))
            
            px_pixels = [p[0] / 1000.0 * img_width for p in points_norm]
            py_pixels = [p[1] / 1000.0 * img_height for p in points_norm]
            
            detections.append(Detection(
                label=label,
                bbox=BBox(
                    x1=min(px_pixels), y1=min(py_pixels),
                    x2=max(px_pixels), y2=max(py_pixels)
                ),
            ))
    
    return detections



# ========== Server ==========
app = FastAPI(
    title="Rex-Omni Detection API",
    version="1.0.0",
    description="OpenAI-compatible API for Rex-Omni",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model
rex_model: Optional[RexOmniWrapper] = None
model_name: str = ""


def load_model(model_path: str, backend: str = "transformers"):
    """Load RexOmniWrapper"""
    global rex_model, model_name

    print(f"Loading RexOmniWrapper from: {model_path}")
    print(f"Backend: {backend}")

    rex_model = RexOmniWrapper(
        model_path=model_path,
        backend=backend,
        quantization="4bit",  # 🔥 新增此参数，启用4-bit量化
        max_tokens=2048,
        temperature=0.01,
        top_p=0.05,
        top_k=1,
        repetition_penalty=1.05,
        min_pixels=16 * 28 * 28,
        max_pixels=2560 * 28 * 28,
    )

    model_name = model_path
    print("Model loaded successfully!")


def decode_base64_image(image_data: str) -> Image.Image:
    """Decode base64 image to PIL Image"""
    if image_data.startswith("data:image"):
        base64_part = image_data.split(",", 1)[1]
    else:
        base64_part = image_data

    image_bytes = base64.b64decode(base64_part)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def extract_image_from_messages(messages: List[ChatMessage]) -> Optional[Image.Image]:
    """Extract image from OpenAI format messages"""
    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "image_url":
                        url = block.get("image_url", {}).get("url", "")
                        if url.startswith("data:image") or not url.startswith("http"):
                            return decode_base64_image(url)
                    elif block.get("type") == "image":
                        img_data = block.get("image", "")
                        if img_data:
                            return decode_base64_image(img_data)
    return None


def extract_text_from_messages(messages: List[ChatMessage]) -> str:
    """Extract text prompt from OpenAI format messages"""
    texts = []
    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            if msg.role == "user":
                texts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text", ""))
    return " ".join(texts)


# ========== API Endpoints ==========
@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible endpoint"""
    if rex_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image = extract_image_from_messages(request.messages)
    text_prompt = extract_text_from_messages(request.messages)

    if image is None:
        raise HTTPException(status_code=400, detail="No image found in messages")

    # Determine task type
    task_key = "detection"
    categories_list = ["object"]

    prompt_lower = text_prompt.lower()
    if "point" in prompt_lower or "locate" in prompt_lower:
        task_key = "pointing"
    elif "keypoint" in prompt_lower or "pose" in prompt_lower:
        task_key = "keypoint"
    elif "ocr" in prompt_lower or "text" in prompt_lower or "read" in prompt_lower:
        task_key = "ocr_box"

    if text_prompt and task_key == "detection":
        categories_str = text_prompt
        for prefix in ["detect ", "find ", "locate ", "detect all ", "find all "]:
            categories_str = categories_str.lower().replace(prefix, "")
        if categories_str:
            categories_list = [c.strip() for c in categories_str.split(",") if c.strip()]

    # Run inference
    start_time = time.time()
    try:
        results = rex_model.inference(
            images=image,
            task=task_key,
            categories=categories_list,
        )
        elapsed = time.time() - start_time
    except Exception as e:
        import traceback
        traceback.print_exc()  # 🔥 强制在终端打印完整报错堆栈
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


    result = results[0]

    if not result.get("success", False):
        error_msg = result.get("error", "Unknown inference error")
        raise HTTPException(status_code=500, detail=error_msg)

    raw_output = result.get("raw_output", "")
    img_width, img_height = image.size

    # Parse detections
    detections = parse_raw_output_to_detections(
        raw_output, img_width, img_height, result.get("extracted_predictions", [])
    )

    # Format result text
    result_text = raw_output
    if not result_text.strip():
        result_text = f"Found {len(detections)} objects."
        for det in detections:
            if det.bbox:
                result_text += f"\n- {det.label}: bbox({det.bbox.x1:.0f}, {det.bbox.y1:.0f}, {det.bbox.x2:.0f}, {det.bbox.y2:.0f})"

    response = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=result_text),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        ),
    )

    print(f"[Chat] task={task_key}, {len(detections)} det, {elapsed:.2f}s")
    return response


@app.post("/v1/detect")
async def detect_objects(request: DetectionRequest):
    """Detection-specific endpoint - returns structured JSON with bbox pixel coordinates"""
    if rex_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Decode image
    try:
        image = decode_base64_image(request.image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

    img_width, img_height = image.size

    # Determine task type
    task_key = TASK_MAP.get(request.task, "detection")

    # Prepare categories
    categories_list = [c.strip() for c in request.categories.split(",") if c.strip()]
    if not categories_list:
        categories_list = ["object"]

    # Run inference
    start_time = time.time()
    try:
        kwargs = {
            "images": image,
            "task": task_key,
            "categories": categories_list,
        }

        if task_key == "keypoint" and request.keypoint_type:
            kwargs["keypoint_type"] = request.keypoint_type
        if task_key == "visual_prompting" and request.visual_prompt_boxes:
            kwargs["visual_prompt_boxes"] = request.visual_prompt_boxes

        results = rex_model.inference(**kwargs)
        elapsed = time.time() - start_time
    except Exception as e:
        import traceback
        traceback.print_exc()  # 🔥 强制在终端打印完整报错堆栈
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


    result = results[0]

    if not result.get("success", False):
        error_msg = result.get("error", "Unknown inference error")
        raise HTTPException(status_code=500, detail=error_msg)

    raw_output = result.get("raw_output", "")
    predictions_raw = result.get("extracted_predictions", [])

    # Parse detections
    detections = parse_raw_output_to_detections(
        raw_output, img_width, img_height, predictions_raw
    )

    print(f"[Detect] task={task_key}, {len(detections)} det, {elapsed:.2f}s")

    response = DetectionResponse(
        id=f"det-{uuid.uuid4().hex[:8]}",
        created=int(time.time()),
        model=model_name,
        task=request.task,
        image_width=img_width,
        image_height=img_height,
        detections=detections,
        raw_output=raw_output,
    )

    return response


@app.get("/v1/models")
async def list_models():
    """List available models"""
    return ModelsResponse(
        data=[
            ModelInfo(
                id=model_name or "rex-omni",
                created=int(time.time()),
                owned_by="IDEA-Research",
            )
        ]
    )


@app.get("/health")
async def health_check():
    """Health check"""
    return {
        "status": "ok" if rex_model is not None else "loading",
        "model": model_name,
        "gpu": "cuda" if torch.cuda.is_available() else "unknown",
    }


# ========== Main ==========
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rex-Omni OpenAI-Compatible API Server")
    parser.add_argument("--model_path", default="IDEA-Research/Rex-Omni",
                       help="Model path or HuggingFace repo ID")
    parser.add_argument("--backend", default="transformers",
                         choices=["transformers", "vllm"],
                         help="Inference backend")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    # Load model
    load_model(args.model_path, args.backend)

    # Start server
    print(f"\n{'='*60}")
    print(f"  Rex-Omni Detection API Server")
    print(f"{'='*60}")
    print(f"  OpenAI API:  http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  Detect API:  http://{args.host}:{args.port}/v1/detect")
    print(f"  Models:      http://{args.host}:{args.port}/v1/models")
    print(f"  Health:      http://{args.host}:{args.port}/v1/health")
    print(f"{'='*60}\n")

    uvicorn.run(app, host=args.host, port=args.port)
