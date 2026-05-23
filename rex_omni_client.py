#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rex-Omni Python Client - 与 API 服务通信完成目标检测

功能:
    1. 图片读取 → base64编码 → 发送到API服务
    2. 接收检测结果（bbox像素坐标）
    3. OpenCV 绘制检测框 + 保存结果图片

用法:
    python rex_omni_client.py --image test.jpg --categories "person, car, dog"
    python rex_omni_client.py --image test.jpg --task detection --categories "person"
    python rex_omni_client.py --image test.jpg --task pointing --categories "cup"
    python rex_omni_client.py --image test.jpg --task keypoint --categories "person" --keypoint_type person
"""

import argparse
import base64
import json
import os
import sys
import time

import cv2
import numpy as np
import requests
from PIL import Image


# ========== 配置 ==========

DEFAULT_API_URL = "http://localhost:8000"
COLORS = [
    (0, 255, 0),    # 绿
    (255, 0, 0),    # 蓝 (OpenCV BGR)
    (0, 0, 255),    # 红
    (255, 255, 0),  # 青
    (255, 0, 255),  # 紫
    (0, 255, 255),  # 黄
    (128, 255, 0),
    (255, 128, 0),
    (0, 128, 255),
    (128, 0, 255),
]


# ========== 图片处理 ==========

def image_to_base64(image_path: str) -> str:
    """读取图片文件，转为base64字符串"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def load_image_cv2(image_path: str) -> np.ndarray:
    """用OpenCV读取图片（用于绘制结果）"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    return img


# ========== API 通信 ==========

def call_detect_api(
    image_path: str,
    task: str = "detection",
    categories: str = "person, car, dog",
    keypoint_type: str = None,
    visual_prompt_boxes: list = None,
    api_url: str = DEFAULT_API_URL,
    timeout: int = 120,
) -> dict:
    """
    调用 /v1/detect 接口，返回结构化检测结果
    
    返回格式:
    {
        "id": "det-xxx",
        "task": "detection",
        "image_width": 1920,
        "image_height": 1080,
        "detections": [
            {
                "label": "person",
                "bbox": {"x1": 100.0, "y1": 200.0, "x2": 300.0, "y2": 500.0},
                "confidence": null
            },
            ...
        ],
        "raw_output": "<|object_ref_start|>..."
    }
    """
    b64_image = image_to_base64(image_path)

    payload = {
        "image": b64_image,
        "task": task,
        "categories": categories,
        "max_tokens": 1024,
        "temperature": 0.01,
    }

    if keypoint_type:
        payload["keypoint_type"] = keypoint_type
    if visual_prompt_boxes:
        payload["visual_prompt_boxes"] = visual_prompt_boxes

    endpoint = f"{api_url}/v1/detect"

    print(f"[请求] {endpoint}")
    print(f"  任务: {task}")
    print(f"  类别: {categories}")

    start_time = time.time()
    response = requests.post(endpoint, json=payload, timeout=timeout)
    elapsed = time.time() - start_time

    if response.status_code != 200:
        print(f"[错误] HTTP {response.status_code}: {response.text}")
        return None

    result = response.json()
    num_det = len(result.get("detections", []))
    print(f"[响应] {num_det} 个目标, 耗时 {elapsed:.2f}s")

    return result


def call_chat_api(
    image_path: str,
    prompt: str = "Detect all objects in the image.",
    api_url: str = DEFAULT_API_URL,
    timeout: int = 120,
) -> dict:
    """
    调用 /v1/chat/completions 接口（OpenAI兼容格式）
    
    返回格式:
    {
        "id": "chatcmpl-xxx",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "检测结果文本..."
                }
            }
        ]
    }
    """
    b64_image = image_to_base64(image_path)

    payload = {
        "model": "rex-omni",
        "max_tokens": 1024,
        "temperature": 0.01,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}"
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    }

    endpoint = f"{api_url}/v1/chat/completions"

    print(f"[请求] {endpoint}")
    print(f"  Prompt: {prompt}")

    start_time = time.time()
    response = requests.post(endpoint, json=payload, timeout=timeout)
    elapsed = time.time() - start_time

    if response.status_code != 200:
        print(f"[错误] HTTP {response.status_code}: {response.text}")
        return None

    result = response.json()
    content = result["choices"][0]["message"]["content"]
    print(f"[响应] 耗时 {elapsed:.2f}s")
    print(f"[内容] {content[:200]}...")

    return result


def check_health(api_url: str = DEFAULT_API_URL) -> bool:
    """检查API服务是否可用"""
    try:
        resp = requests.get(f"{api_url}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            print(f"[健康] 状态: {data.get('status')}, 模型: {data.get('model')}")
            return data.get("status") == "ok"
        return False
    except requests.exceptions.ConnectionError:
        print(f"[错误] 无法连接到 {api_url}，请确认服务已启动")
        return False


# ========== 结果绘制 ==========

def draw_detections(
    image: np.ndarray,
    detections: list,
    font_scale: float = 0.7,
    thickness: int = 2,
    show_labels: bool = True,
) -> np.ndarray:
    """
    在图片上绘制检测框和标签
    
    参数:
        image: OpenCV图片 (BGR格式)
        detections: API返回的detections列表
        font_scale: 字体大小
        thickness: 线宽
        show_labels: 是否显示标签文字
    
    返回:
        绘制后的图片
    """
    result_img = image.copy()

    for i, det in enumerate(detections):
        label = det.get("label", "unknown")
        color = COLORS[i % len(COLORS)]

        # 绘制 bbox
        bbox = det.get("bbox")
        if bbox:
            x1 = int(bbox["x1"])
            y1 = int(bbox["y1"])
            x2 = int(bbox["x2"])
            y2 = int(bbox["y2"])

            # 检查坐标是否合理
            h, w = result_img.shape[:2]
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            # 画矩形框
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, thickness)

            # 画标签
            if show_labels:
                text = label
                if det.get("confidence"):
                    text += f" {det['confidence']:.2f}"

                # 计算文字背景区域
                (text_w, text_h), baseline = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )

                # 标签位置：框上方，如果空间不够则放在框内顶部
                label_y = y1 - text_h - 5
                if label_y < 0:
                    label_y = y1 + text_h + 5

                # 画标签背景
                cv2.rectangle(
                    result_img,
                    (x1, label_y - text_h - 2),
                    (x1 + text_w + 4, label_y + 2),
                    color,
                    -1,  # 填充
                )

                # 画标签文字（白色）
                cv2.putText(
                    result_img,
                    text,
                    (x1 + 2, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                    cv2.LINE_AA,
                )

        # 绘制 points（pointing任务）
        points = det.get("points")
        if points:
            for pt in points:
                px, py = int(pt[0]), int(pt[1])
                cv2.circle(result_img, (px, py), 8, color, -1)
                cv2.circle(result_img, (px, py), 8, (255, 255, 255), 2)
                if show_labels:
                    cv2.putText(
                        result_img, label,
                        (px + 12, py - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        color, thickness, cv2.LINE_AA,
                    )

    return result_img


def save_result(image: np.ndarray, output_path: str):
    """保存结果图片"""
    cv2.imwrite(output_path, image)
    print(f"[保存] {output_path}")


# ========== 主程序 ==========

def main():
    parser = argparse.ArgumentParser(description="Rex-Omni Python Client")
    parser.add_argument("--image", required=True, help="输入图片路径")
    parser.add_argument("--task", default="detection",
                       choices=["detection", "pointing", "keypoint",
                               "ocr_box", "ocr_polygon", "visual_prompting"],
                       help="任务类型")
    parser.add_argument("--categories", default="person, car, dog",
                       help="检测类别，逗号分隔")
    parser.add_argument("--keypoint_type", default=None,
                       choices=["person", "hand", "animal"],
                       help="关键点类型（仅keypoint任务）")
    parser.add_argument("--api_url", default=DEFAULT_API_URL,
                       help="API服务地址")
    parser.add_argument("--output", default=None,
                       help="输出图片路径（默认: input_det.jpg）")
    parser.add_argument("--timeout", type=int, default=120,
                       help="请求超时时间（秒）")
    parser.add_argument("--font_scale", type=float, default=0.7,
                       help="标签字体大小")
    parser.add_argument("--thickness", type=int, default=2,
                       help="框线宽度")
    parser.add_argument("--no_labels", action="store_true",
                       help="不显示标签文字")
    parser.add_argument("--save_json", action="store_true",
                       help="同时保存检测结果JSON")
    parser.add_argument("--show_raw", action="store_true",
                       help="打印模型原始输出")
    args = parser.parse_args()

    # 检查服务可用性
    if not check_health(args.api_url):
        sys.exit(1)

    # 读取输入图片
    cv_image = load_image_cv2(args.image)
    print(f"[图片] {args.image} ({cv_image.shape[1]}x{cv_image.shape[0]})")

    # 调用API
    result = call_detect_api(
        image_path=args.image,
        task=args.task,
        categories=args.categories,
        keypoint_type=args.keypoint_type,
        api_url=args.api_url,
        timeout=args.timeout,
    )

    if result is None:
        sys.exit(1)

    # 解析检测结果
    detections = result.get("detections", [])
    img_w = result.get("image_width", cv_image.shape[1])
    img_h = result.get("image_height", cv_image.shape[0])

    # 打印检测结果
    print(f"\n{'='*50}")
    print(f"检测结果: {len(detections)} 个目标")
    print(f"{'='*50}")
    for i, det in enumerate(detections):
        label = det.get("label", "?")
        bbox = det.get("bbox")
        points = det.get("points")
        conf = det.get("confidence")

        if bbox:
            print(f"  [{i+1}] {label}: bbox({bbox['x1']:.0f}, {bbox['y1']:.0f}, "
                  f"{bbox['x2']:.0f}, {bbox['y2']:.0f})"
                  + (f" conf={conf:.2f}" if conf else ""))
        elif points:
            pts_str = ", ".join([f"({p[0]:.0f},{p[1]:.0f})" for p in points])
            print(f"  [{i+1}] {label}: points({pts_str})")
        else:
            print(f"  [{i+1}] {label}")

    # 显示原始输出
    if args.show_raw:
        print(f"\n{'='*50}")
        print("模型原始输出:")
        print(f"{'='*50}")
        print(result.get("raw_output", ""))

    # 绘制检测结果
    result_img = draw_detections(
        cv_image,
        detections,
        font_scale=args.font_scale,
        thickness=args.thickness,
        show_labels=not args.no_labels,
    )

    # 保存结果图片
    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(args.image)
        output_path = f"{base}_det{ext}"

    save_result(result_img, output_path)

    # 保存JSON结果
    if args.save_json:
        json_path = output_path.replace(ext, ".json")
        # 只保存关键信息，不保存base64图片数据
        save_data = {
            "image": args.image,
            "task": args.task,
            "categories": args.categories,
            "image_width": img_w,
            "image_height": img_h,
            "detections": detections,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        print(f"[JSON] {json_path}")

    # 显示结果（可选）
    try:
        cv2.imshow("Rex-Omni Detection Result", result_img)
        print("\n[提示] 按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        print("[提示] 无法显示窗口，请查看保存的图片")


if __name__ == "__main__":
    main()
