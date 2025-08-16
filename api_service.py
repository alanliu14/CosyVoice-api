#!/usr/bin/env python3
"""
CosyVoice统一API服务
集成所有TTS功能：零延迟缓存、GPU优化、多种输出模式、音色管理
"""

import os
import sys
import json
import asyncio
import logging
import base64
from typing import Dict, List, Optional
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# 音频处理
import numpy as np
import torch
import torchaudio

# 导入缓存音色管理器和工具
from cached_voice_manager import cached_voice_manager, use_cached_voice
from audio_utils import numpy_to_wav_bytes

# CosyVoice 相关
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{ROOT_DIR}/third_party/Matcha-TTS')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CosyVoiceAPIService:
    """CosyVoice统一API服务"""
    
    def __init__(self, model_dir: str = "pretrained_models/CosyVoice2-0.5B"):
        self.model_dir = model_dir
        self.cosyvoice = None
        self.sample_rate = 24000
        self.is_ready = False
        
        # GPU优化配置
        self.use_gpu = torch.cuda.is_available()
        self.use_fp16 = self.use_gpu
        
        if self.use_gpu:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision('medium')
            logger.info(f"🎮 GPU检测: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("⚠️ GPU不可用，将使用CPU模式")
    
    async def initialize_model(self):
        """初始化模型"""
        try:
            logger.info(f"🚀 CosyVoice API服务初始化")
            
            # 优先使用缓存管理器的模型
            if cached_voice_manager.cosyvoice:
                self.cosyvoice = cached_voice_manager.cosyvoice
                self.sample_rate = self.cosyvoice.sample_rate
                logger.info("✅ 使用缓存管理器的预加载模型")
            else:
                logger.info("🔄 加载新模型实例...")
                from cosyvoice.cli.cosyvoice import CosyVoice2
                
                self.cosyvoice = CosyVoice2(
                    self.model_dir, 
                    load_jit=self.use_gpu,
                    load_trt=False, 
                    load_vllm=False, 
                    fp16=self.use_fp16
                )
                self.sample_rate = self.cosyvoice.sample_rate
            
            # GPU优化
            if self.use_gpu:
                torch.cuda.empty_cache()
                memory_gb = torch.cuda.memory_allocated(0) / 1024**3
                logger.info(f"📈 GPU内存: {memory_gb:.2f} GB")
            
            self.is_ready = True
            await self.check_system_status()
            
        except Exception as e:
            logger.error(f"❌ API服务初始化失败: {e}")
            raise e
    
    def generate_tts(self, voice_name: str, text: str):
        """统一的TTS生成方法，根据音色类型选择正确的推理路径"""
        if is_pretrained_voice(voice_name):
            logger.info(f"🎯 预训练TTS: '{voice_name}' (使用优化SFT路径)")
            # 预训练音色使用优化的路径，仍通过cached_voice_manager但标记为预训练
            return use_cached_voice(voice_name, text, self.cosyvoice, cached_voice_manager)
        else:
            has_cache = cached_voice_manager.get_voice_info(voice_name).get('has_cached_features', False)
            logger.info(f"🎵 零样本TTS: '{voice_name}' [{('零延迟' if has_cache else '标准')}]")
            return use_cached_voice(voice_name, text, self.cosyvoice, cached_voice_manager)

    async def check_system_status(self):
        """检查系统状态"""
        try:
            voices = cached_voice_manager.list_voices()
            cached_count = sum(1 for v in voices if cached_voice_manager.get_voice_info(v).get('has_cached_features', False))
            
            # 检查预训练音色
            pretrained_count = 0
            voice_dir = Path("voice")
            if voice_dir.exists():
                pretrained_count = len(list(voice_dir.glob("*.pt")))
            
            logger.info(f"📊 系统状态:")
            logger.info(f"   零样本音色: {len(voices)} (缓存: {cached_count})")
            logger.info(f"   预训练音色: {pretrained_count}")
            logger.info(f"   设备: {'GPU' if self.use_gpu else 'CPU'} + {'FP16' if self.use_fp16 else 'FP32'}")
            
        except Exception as e:
            logger.warning(f"⚠️ 系统状态检查失败: {e}")


# 创建服务实例
api_service = CosyVoiceAPIService()

# Lifespan事件处理
@asynccontextmanager
async def lifespan(app: FastAPI):
    await api_service.initialize_model()
    yield

app = FastAPI(
    title="CosyVoice API服务",
    description="零延迟缓存 + GPU优化 + 多种输出模式的统一TTS服务",
    version="8.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def create_sse_event(event_type: str, data: dict) -> str:
    """创建SSE事件"""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


def get_all_available_voices():
    """获取所有可用音色（零样本+预训练）"""
    cached_voices = cached_voice_manager.list_voices()
    pretrained_voices = []
    voice_dir = Path("voice")
    if voice_dir.exists():
        pretrained_voices = [pt_file.stem for pt_file in voice_dir.glob("*.pt")]
    return cached_voices + pretrained_voices


def is_pretrained_voice(voice_name: str) -> bool:
    """检查是否为预训练音色"""
    voice_dir = Path("voice")
    if voice_dir.exists():
        return (voice_dir / f"{voice_name}.pt").exists()
    return False


@app.get("/")
async def root():
    """服务器状态和功能概览"""
    voices = cached_voice_manager.list_voices()
    cached_count = sum(1 for v in voices if cached_voice_manager.get_voice_info(v).get('has_cached_features', False))
    
    # 预训练音色统计
    pretrained_count = 0
    voice_dir = Path("voice")
    if voice_dir.exists():
        pretrained_count = len(list(voice_dir.glob("*.pt")))
    
    gpu_info = {}
    if api_service.use_gpu:
        gpu_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2)
        }
    
    return {
        "service": "CosyVoice API服务",
        "version": "8.0.0",
        "features": [
            "🚀 零延迟特征缓存",
            "🎮 GPU + FP16 优化", 
            "🌊 SSE实时流式",
            "📁 WAV流式输出",
            "🎵 完整音色管理",
            "🎯 预训练音色支持",
            "📊 性能监控"
        ],
        "status": "ready" if api_service.is_ready else "loading",
        "hardware": {
            "device": "GPU" if api_service.use_gpu else "CPU",
            "precision": "FP16" if api_service.use_fp16 else "FP32",
            **gpu_info
        },
        "voices": {
            "zero_shot": {"total": len(voices), "cached": cached_count},
            "pretrained": pretrained_count,
            "total": len(voices) + pretrained_count
        },
        "endpoints": {
            "sse_streaming": "POST /v1/audio/speech/sse",
            "wav_streaming": "POST /v1/audio/speech/wav", 
            "standard_tts": "POST /v1/audio/speech",
            "voice_management": "GET /voices, POST /voices/add",
            "performance": "GET /performance, POST /benchmark"
        }
    }


# ==================== TTS端点 ====================

@app.post("/v1/audio/speech/sse")
async def sse_streaming_tts(
    voice_name: str = Form(...),
    text: str = Form(...)
):
    """SSE实时流式TTS"""
    if not api_service.is_ready:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    if voice_name not in cached_voice_manager.list_voices():
        available = ", ".join(cached_voice_manager.list_voices())
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_name}. 可用: {available}")
    
    has_cache = cached_voice_manager.get_voice_info(voice_name).get('has_cached_features', False)
    
    async def generate_sse_stream():
        try:
            yield create_sse_event("start", {
                "voice": voice_name,
                "text": text,
                "has_cache": has_cache,
                "mode": "零延迟" if has_cache else "标准",
                "timestamp": datetime.now().isoformat()
            })
            
            logger.info(f"🌊 SSE流式: '{voice_name}' [{('零延迟' if has_cache else '标准')}]")
            
            chunk_count = 0
            total_samples = 0
            start_time = datetime.now()
            
            for chunk in api_service.generate_tts(voice_name, text):
                chunk_count += 1
                current_time = datetime.now()
                
                audio_tensor = chunk['tts_speech']
                audio_samples = audio_tensor.shape[1]
                total_samples += audio_samples
                
                # Base64编码
                audio_data = (audio_tensor.numpy() * (2 ** 15)).astype(np.int16)
                audio_base64 = base64.b64encode(audio_data.tobytes()).decode('utf-8')
                
                # 性能统计
                elapsed = (current_time - start_time).total_seconds()
                audio_duration = total_samples / api_service.sample_rate
                rtf = elapsed / audio_duration if audio_duration > 0 else 0
                
                yield create_sse_event("audio", {
                    "chunk": chunk_count,
                    "audio": audio_base64,
                    "samples": audio_samples,
                    "duration_ms": int(audio_samples / api_service.sample_rate * 1000),
                    "rtf": round(rtf, 3),
                    "cache_mode": has_cache
                })
                
                await asyncio.sleep(0.001)
            
            total_time = (datetime.now() - start_time).total_seconds()
            final_rtf = total_time / audio_duration if audio_duration > 0 else 0
            
            yield create_sse_event("complete", {
                "total_chunks": chunk_count,
                "total_duration_ms": int(audio_duration * 1000),
                "generation_time_ms": int(total_time * 1000),
                "final_rtf": round(final_rtf, 3),
                "cache_mode": has_cache
            })
            
            logger.info(f"✅ SSE完成: RTF={final_rtf:.3f}")
            
        except Exception as e:
            logger.error(f"SSE流式失败: {e}")
            yield create_sse_event("error", {"error": str(e)})
    
    return StreamingResponse(
        generate_sse_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
    )


@app.post("/v1/audio/speech/wav")
async def wav_streaming_tts(
    voice_name: str = Form(...),
    text: str = Form(...)
):
    """WAV流式TTS"""
    if not api_service.is_ready:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    if voice_name not in cached_voice_manager.list_voices():
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_name}")
    
    async def generate_wav_stream():
        try:
            audio_chunks = []
            for chunk in api_service.generate_tts(voice_name, text):
                audio_chunks.append(chunk['tts_speech'])
            
            if audio_chunks:
                full_audio = torch.cat(audio_chunks, dim=1)
                wav_bytes = numpy_to_wav_bytes(full_audio.numpy(), api_service.sample_rate)
                yield wav_bytes
                
        except Exception as e:
            logger.error(f"WAV流式失败: {e}")
            raise e
    
    return StreamingResponse(
        generate_wav_stream(),
        media_type="audio/wav",
        headers={"Content-Type": "audio/wav"}
    )


@app.post("/v1/audio/speech")
async def standard_tts(
    voice_name: str = Form(...),
    text: str = Form(...),
    format: str = Form(default="wav")
):
    """标准TTS"""
    if not api_service.is_ready:
        raise HTTPException(status_code=503, detail="服务未就绪")
    
    # 检查音色是否存在（支持零样本和预训练音色）
    all_voices = get_all_available_voices()
    if voice_name not in all_voices:
        available = ", ".join(all_voices)
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_name}. 可用: {available}")
    
    try:
        start_time = datetime.now()
        audio_chunks = []
        
        # 确定音色类型和缓存状态
        if is_pretrained_voice(voice_name):
            has_cache = True  # 预训练音色始终有缓存
            voice_type = "pretrained"
        else:
            has_cache = cached_voice_manager.get_voice_info(voice_name).get('has_cached_features', False)
            voice_type = "zero_shot"
        
        # 使用统一的TTS生成方法
        for chunk in api_service.generate_tts(voice_name, text):
            audio_chunks.append(chunk['tts_speech'])
        
        if audio_chunks:
            full_audio = torch.cat(audio_chunks, dim=1)
            wav_bytes = numpy_to_wav_bytes(full_audio.numpy(), api_service.sample_rate)
            
            total_time = (datetime.now() - start_time).total_seconds()
            audio_duration = full_audio.shape[1] / api_service.sample_rate
            rtf = total_time / audio_duration
            
            logger.info(f"✅ 标准TTS完成: RTF={rtf:.3f} [{voice_type}]")
            
            return StreamingResponse(
                iter([wav_bytes]),
                media_type="audio/wav",
                headers={
                    "Content-Length": str(len(wav_bytes)),
                    "X-RTF": str(round(rtf, 3)),
                    "X-Cache-Mode": str(has_cache),
                    "X-Voice-Type": voice_type
                }
            )
        else:
            raise HTTPException(status_code=500, detail="音频生成失败")
            
    except Exception as e:
        logger.error(f"标准TTS失败: {e}")
        raise HTTPException(status_code=500, detail=f"TTS失败: {str(e)}")


# ==================== 音色管理 ====================

@app.get("/voices")
async def list_voices():
    """获取所有音色及状态"""
    voices = cached_voice_manager.list_voices()
    voice_details = []
    
    for voice_name in voices:
        info = cached_voice_manager.get_voice_info(voice_name)
        has_cache = info.get('has_cached_features', False)
        
        voice_details.append({
            "name": voice_name,
            "type": "zero_shot",
            "description": info.get("description", ""),
            "has_cache": has_cache,
            "performance": "🚀 零延迟" if has_cache else "⚠️ 有延迟"
        })
    
    # 添加预训练音色
    voice_dir = Path("voice")
    if voice_dir.exists():
        for pt_file in voice_dir.glob("*.pt"):
            voice_name = pt_file.stem
            voice_details.append({
                "name": voice_name,
                "type": "pretrained",
                "description": f"预训练音色 ({pt_file.stat().st_size / (1024*1024):.1f} MB)",
                "has_cache": True,
                "performance": "🎯 预训练"
            })
    
    cached_count = sum(1 for v in voice_details if v["has_cache"])
    
    return {
        "voices": voice_details,
        "summary": {
            "total": len(voice_details),
            "zero_shot": len(voices),
            "pretrained": len(voice_details) - len(voices),
            "cached": cached_count
        }
    }


@app.post("/voices/add")
async def add_voice(
    voice_name: str = Form(...),
    prompt_text: str = Form(...),
    description: str = Form(default=""),
    audio_file: UploadFile = File(...)
):
    """添加音色并自动预提取特征"""
    try:
        temp_path = f"temp_{voice_name}_{audio_file.filename}"
        with open(temp_path, "wb") as f:
            content = await audio_file.read()
            f.write(content)
        
        logger.info(f"🎵 添加音色: {voice_name}")
        success = cached_voice_manager.add_voice(voice_name, temp_path, prompt_text, description)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if success:
            has_cache = cached_voice_manager.get_voice_info(voice_name).get('has_cached_features', False)
            return {
                "status": "success",
                "message": f"音色 '{voice_name}' 添加成功",
                "has_cached_features": has_cache,
                "performance": "🚀 零延迟就绪" if has_cache else "⚠️ 缓存失败"
            }
        else:
            raise HTTPException(status_code=500, detail="添加音色失败")
            
    except Exception as e:
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=f"添加失败: {str(e)}")


# ==================== 性能监控 ====================

@app.get("/performance")
async def get_performance():
    """性能监控信息"""
    voices = cached_voice_manager.list_voices()
    cached_count = sum(1 for v in voices if cached_voice_manager.get_voice_info(v).get('has_cached_features', False))
    
    # 预训练音色统计
    pretrained_count = 0
    voice_dir = Path("voice")
    if voice_dir.exists():
        pretrained_count = len(list(voice_dir.glob("*.pt")))
    
    gpu_info = {}
    if api_service.use_gpu:
        gpu_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_allocated": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
            "gpu_memory_total": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        }
    
    return {
        "hardware": {
            "device": "GPU" if api_service.use_gpu else "CPU",
            "precision": "FP16" if api_service.use_fp16 else "FP32",
            **gpu_info
        },
        "voices": {
            "zero_shot": {"total": len(voices), "cached": cached_count},
            "pretrained": pretrained_count,
            "total": len(voices) + pretrained_count
        },
        "expected_performance": {
            "cached_voices_rtf": "< 0.3 (零延迟)",
            "uncached_voices_rtf": "> 1.0 (有延迟)",
            "pretrained_voices_rtf": "< 0.2 (预训练)",
            "gpu_acceleration": "3-10x 速度提升"
        }
    }


@app.post("/benchmark")
async def benchmark_performance(
    voice_name: str = Form(...),
    iterations: int = Form(default=3),
    text: str = Form(default="性能基准测试文本")
):
    """性能基准测试"""
    if voice_name not in cached_voice_manager.list_voices():
        raise HTTPException(status_code=404, detail=f"音色不存在: {voice_name}")
    
    results = []
    has_cache = cached_voice_manager.get_voice_info(voice_name).get('has_cached_features', False)
    
    logger.info(f"🏃 基准测试: {voice_name} ({iterations}次)")
    
    for i in range(iterations):
        start_time = datetime.now()
        
        audio_chunks = []
        for chunk in api_service.generate_tts(voice_name, text):
            audio_chunks.append(chunk['tts_speech'])
        
        end_time = datetime.now()
        
        if audio_chunks:
            generation_time = (end_time - start_time).total_seconds()
            total_samples = sum(chunk.shape[1] for chunk in audio_chunks)
            audio_duration = total_samples / api_service.sample_rate
            rtf = generation_time / audio_duration
            
            results.append({
                "iteration": i + 1,
                "generation_time": round(generation_time, 3),
                "audio_duration": round(audio_duration, 3),
                "rtf": round(rtf, 3)
            })
    
    rtfs = [r["rtf"] for r in results]
    avg_rtf = sum(rtfs) / len(rtfs)
    
    return {
        "voice_name": voice_name,
        "has_cache": has_cache,
        "iterations": iterations,
        "results": results,
        "statistics": {
            "average_rtf": round(avg_rtf, 3),
            "min_rtf": round(min(rtfs), 3),
            "max_rtf": round(max(rtfs), 3),
            "target_rtf": 0.3 if has_cache else 1.0,
            "performance_grade": "🚀 优秀" if avg_rtf < 0.5 else "✅ 良好" if avg_rtf < 1.0 else "⚠️ 需优化"
        }
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model_dir", default="pretrained_models/CosyVoice2-0.5B")
    
    args = parser.parse_args()
    api_service.model_dir = args.model_dir
    
    print(f"""
🚀 CosyVoice API服务启动中...
📡 地址: http://{args.host}:{args.port}

🎯 核心特性:
   ✅ 零延迟特征缓存 (解决1-2秒延迟)
   ✅ GPU + FP16 优化 (3-10x速度提升)  
   ✅ SSE实时流式 (Gemini风格)
   ✅ WAV流式输出 (边生成边保存)
   ✅ 完整音色管理 (零样本+预训练)
   ✅ 性能监控 (实时RTF统计)

🌊 SSE流式测试:
   curl -N -X POST http://localhost:{args.port}/v1/audio/speech/sse \\
     -F "voice_name=你的音色" -F "text=SSE流式测试"

📁 WAV流式测试:
   curl -X POST http://localhost:{args.port}/v1/audio/speech/wav \\
     -F "voice_name=你的音色" -F "text=WAV流式测试" -o output.wav

📊 性能监控:
   curl http://localhost:{args.port}/performance | jq '.'

🚀 启动完成后访问: http://localhost:{args.port}/docs
""")
    
    uvicorn.run("api_service:app", host=args.host, port=args.port, reload=False)