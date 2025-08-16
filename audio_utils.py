#!/usr/bin/env python3
"""
音频工具 - 处理WAV文件头和音频格式
"""

import struct
import numpy as np
from typing import Generator

def create_wav_header(sample_rate: int, num_channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """创建WAV文件头"""
    # WAV文件头结构
    # 'RIFF' chunk
    chunk_id = b'RIFF'
    chunk_size = 0  # 暂时设为0，后续会更新
    format_type = b'WAVE'
    
    # 'fmt ' subchunk
    fmt_chunk_id = b'fmt '
    fmt_chunk_size = 16
    audio_format = 1  # PCM
    num_channels = num_channels
    sample_rate = sample_rate
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    bits_per_sample = bits_per_sample
    
    # 'data' subchunk header
    data_chunk_id = b'data'
    data_chunk_size = 0  # 暂时设为0，后续会更新
    
    # 打包WAV头
    wav_header = struct.pack('<4sL4s4sLHHLLHH4sL',
                            chunk_id, chunk_size, format_type,
                            fmt_chunk_id, fmt_chunk_size, audio_format,
                            num_channels, sample_rate, byte_rate,
                            block_align, bits_per_sample,
                            data_chunk_id, data_chunk_size)
    
    return wav_header

def create_wav_stream_with_header(audio_generator: Generator, sample_rate: int) -> Generator[bytes, None, None]:
    """创建带WAV头的音频流"""
    # 首先发送WAV头
    wav_header = create_wav_header(sample_rate)
    yield wav_header
    
    # 然后发送音频数据
    for audio_chunk in audio_generator:
        yield audio_chunk

def numpy_to_wav_bytes(audio_tensor, sample_rate: int) -> bytes:
    """将numpy数组转换为完整的WAV文件字节"""
    # 转换为int16
    if audio_tensor.dtype != np.int16:
        audio_data = (audio_tensor * (2 ** 15)).astype(np.int16)
    else:
        audio_data = audio_tensor
    
    # 获取音频数据字节
    audio_bytes = audio_data.tobytes()
    
    # 创建WAV头
    num_channels = 1 if len(audio_data.shape) == 1 else audio_data.shape[0]
    data_size = len(audio_bytes)
    
    # 完整的WAV头（包含正确的文件大小）
    chunk_id = b'RIFF'
    chunk_size = 36 + data_size
    format_type = b'WAVE'
    
    fmt_chunk_id = b'fmt '
    fmt_chunk_size = 16
    audio_format = 1  # PCM
    byte_rate = sample_rate * num_channels * 16 // 8
    block_align = num_channels * 16 // 8
    bits_per_sample = 16
    
    data_chunk_id = b'data'
    data_chunk_size = data_size
    
    wav_header = struct.pack('<4sL4s4sLHHLLHH4sL',
                            chunk_id, chunk_size, format_type,
                            fmt_chunk_id, fmt_chunk_size, audio_format,
                            num_channels, sample_rate, byte_rate,
                            block_align, bits_per_sample,
                            data_chunk_id, data_chunk_size)
    
    return wav_header + audio_bytes

async def generate_wav_stream(audio_generator, sample_rate: int):
    """异步生成WAV流"""
    # 发送WAV头
    wav_header = create_wav_header(sample_rate)
    yield wav_header
    
    # 发送音频数据
    async for chunk in audio_generator:
        yield chunk