#!/usr/bin/env python3
"""
缓存音色管理系统 - 预提取音频特征，实现零延迟 TTS
解决用户反馈的1-2秒特征提取延迟问题
"""

import os
import sys
import json
import pickle
import shutil
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import torch
import torchaudio


class CachedVoiceManager:
    """音色管理器 - 支持音频特征预提取和缓存"""
    
    def __init__(self, voices_dir: str = "cached_voices", cache_dir: str = "voice_features"):
        self.voices_dir = Path(voices_dir)
        self.cache_dir = Path(cache_dir)
        self.voices_dir.mkdir(exist_ok=True)
        self.cache_dir.mkdir(exist_ok=True)
        
        self.config_file = self.voices_dir / "voices_config.json"
        self.voices_config = self._load_config()
        
        # 预训练音色缓存
        self.pretrained_cache = {}
        
        # CosyVoice 相关
        self.cosyvoice = None
        self.frontend = None
        self._init_cosyvoice()
    
    def _init_cosyvoice(self):
        """初始化 CosyVoice 模型和前端"""
        try:
            sys.path.append('third_party/Matcha-TTS')
            from cosyvoice.cli.cosyvoice import CosyVoice2
            
            model_dir = "pretrained_models/CosyVoice2-0.5B"
            self.cosyvoice = CosyVoice2(model_dir, load_jit=False, load_trt=False, load_vllm=False, fp16=False)
            self.frontend = self.cosyvoice.frontend
            
            print(f"✅ CosyVoice2 模型加载完成，采样率: {self.cosyvoice.sample_rate} Hz")
            
        except Exception as e:
            print(f"⚠️ CosyVoice 模型加载失败: {e}")
            print("   特征预提取功能将不可用")
    
    def _load_config(self) -> Dict:
        """加载音色配置"""
        if self.config_file.exists():
            with open(self.config_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def _save_config(self):
        """保存音色配置"""
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(self.voices_config, f, ensure_ascii=False, indent=2)
    
    def _get_audio_hash(self, audio_path: str) -> str:
        """计算音频文件的哈希值"""
        with open(audio_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def _extract_audio_features(self, audio_path: str, prompt_text: str) -> Dict:
        """预提取音频特征 - 这是关键的优化步骤"""
        if not self.cosyvoice or not self.frontend:
            raise RuntimeError("CosyVoice 模型未加载，无法提取特征")
        
        print(f"🔄 正在预提取音频特征: {audio_path}")
        start_time = datetime.now()
        
        try:
            # 加载音频
            from cosyvoice.utils.file_utils import load_wav
            prompt_speech_16k = load_wav(audio_path, 16000)
            
            # 提取文本token
            prompt_text_token, prompt_text_token_len = self.frontend._extract_text_token(prompt_text)
            
            # 重采样音频
            prompt_speech_resample = torchaudio.transforms.Resample(
                orig_freq=16000, 
                new_freq=self.cosyvoice.sample_rate
            )(prompt_speech_16k)
            
            # 提取音频特征（这些操作通常耗时1-2秒）
            speech_feat, speech_feat_len = self.frontend._extract_speech_feat(prompt_speech_resample)
            speech_token, speech_token_len = self.frontend._extract_speech_token(prompt_speech_16k)
            embedding = self.frontend._extract_spk_embedding(prompt_speech_16k)
            
            # CosyVoice2特定处理
            if self.cosyvoice.sample_rate == 24000:
                # force speech_feat % speech_token = 2
                token_len = min(int(speech_feat.shape[1] / 2), speech_token.shape[1])
                speech_feat = speech_feat[:, :2 * token_len]
                speech_feat_len = torch.tensor([2 * token_len])
                speech_token = speech_token[:, :token_len]
                speech_token_len = torch.tensor([token_len])
            
            # 封装特征数据
            cached_features = {
                'prompt_text_token': prompt_text_token,
                'prompt_text_token_len': prompt_text_token_len,
                'speech_feat': speech_feat,
                'speech_feat_len': speech_feat_len,
                'speech_token': speech_token,
                'speech_token_len': speech_token_len,
                'embedding': embedding,
                'prompt_speech_16k': prompt_speech_16k,
                'sample_rate': self.cosyvoice.sample_rate,
                'extracted_time': datetime.now().isoformat(),
                'audio_hash': self._get_audio_hash(audio_path)
            }
            
            extraction_time = (datetime.now() - start_time).total_seconds()
            print(f"✅ 特征提取完成，耗时: {extraction_time:.2f} 秒")
            
            return cached_features
            
        except Exception as e:
            print(f"❌ 特征提取失败: {e}")
            raise e
    
    def _save_cached_features(self, voice_name: str, features: Dict):
        """保存缓存的特征到磁盘"""
        cache_file = self.cache_dir / f"{voice_name}.pkl"
        with open(cache_file, 'wb') as f:
            pickle.dump(features, f)
        print(f"💾 特征缓存已保存: {cache_file}")
    
    def _load_cached_features(self, voice_name: str) -> Optional[Dict]:
        """从磁盘加载缓存的特征"""
        cache_file = self.cache_dir / f"{voice_name}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"⚠️ 加载缓存特征失败: {e}")
        return None
    
    def add_voice(self, voice_name: str, audio_path: str, prompt_text: str, description: str = "") -> bool:
        """
        添加新音色并预提取特征
        
        Args:
            voice_name: 音色名称
            audio_path: 音频文件路径
            prompt_text: 音频对应的文本内容
            description: 音色描述
        """
        try:
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"音频文件不存在: {audio_path}")
            
            print(f"🎵 添加音色: {voice_name}")
            
            # 复制音频文件到管理目录
            audio_filename = f"{voice_name}.{Path(audio_path).suffix[1:]}"
            target_path = self.voices_dir / audio_filename
            shutil.copy2(audio_path, target_path)
            
            # 预提取音频特征（关键优化步骤）
            if self.cosyvoice and self.frontend:
                try:
                    cached_features = self._extract_audio_features(str(target_path), prompt_text)
                    self._save_cached_features(voice_name, cached_features)
                    
                    print(f"🚀 音色 '{voice_name}' 特征预提取完成！")
                    print(f"   现在使用此音色时将跳过1-2秒的特征提取延迟")
                    
                    has_cached_features = True
                except Exception as e:
                    print(f"⚠️ 特征预提取失败: {e}")
                    print(f"   音色仍可使用，但会有特征提取延迟")
                    has_cached_features = False
            else:
                print(f"⚠️ CosyVoice 模型未加载，跳过特征预提取")
                has_cached_features = False
            
            # 保存配置
            self.voices_config[voice_name] = {
                "audio_file": str(target_path),
                "prompt_text": prompt_text,
                "description": description,
                "added_time": datetime.now().isoformat(),
                "original_file": audio_path,
                "has_cached_features": has_cached_features,
                "audio_hash": self._get_audio_hash(str(target_path))
            }
            
            self._save_config()
            print(f"✅ 音色 '{voice_name}' 添加成功!")
            
            return True
            
        except Exception as e:
            print(f"❌ 添加音色失败: {e}")
            return False
    
    def remove_voice(self, voice_name: str) -> bool:
        """删除音色和其缓存的特征"""
        try:
            if voice_name not in self.voices_config:
                print(f"❌ 音色 '{voice_name}' 不存在")
                return False
            
            # 删除音频文件
            audio_file = self.voices_config[voice_name]["audio_file"]
            if os.path.exists(audio_file):
                os.remove(audio_file)
            
            # 删除缓存的特征
            cache_file = self.cache_dir / f"{voice_name}.pkl"
            if cache_file.exists():
                os.remove(cache_file)
                print(f"🗑️ 删除缓存特征: {cache_file}")
            
            # 删除配置
            del self.voices_config[voice_name]
            self._save_config()
            
            print(f"✅ 音色 '{voice_name}' 删除成功!")
            return True
            
        except Exception as e:
            print(f"❌ 删除音色失败: {e}")
            return False
    
    def list_voices(self) -> List[str]:
        """获取所有可用音色名称"""
        return list(self.voices_config.keys())
    
    def get_voice_info(self, voice_name: str) -> Optional[Dict]:
        """获取音色信息"""
        return self.voices_config.get(voice_name)
    
    def get_cached_features(self, voice_name: str) -> Optional[Dict]:
        """获取缓存的音频特征"""
        if voice_name not in self.voices_config:
            return None
        
        config = self.voices_config[voice_name]
        
        # 检查是否有缓存特征
        if not config.get('has_cached_features', False):
            return None
        
        # 加载缓存特征
        cached_features = self._load_cached_features(voice_name)
        if not cached_features:
            return None
        
        # 验证音频文件是否改变
        current_hash = self._get_audio_hash(config["audio_file"])
        cached_hash = cached_features.get('audio_hash', '')
        
        if current_hash != cached_hash:
            print(f"⚠️ 音频文件已改变，缓存特征无效: {voice_name}")
            return None
        
        return cached_features
    
    def refresh_voice_features(self, voice_name: str) -> bool:
        """重新提取音色特征"""
        if voice_name not in self.voices_config:
            print(f"❌ 音色 '{voice_name}' 不存在")
            return False
        
        if not self.cosyvoice or not self.frontend:
            print(f"❌ CosyVoice 模型未加载")
            return False
        
        try:
            config = self.voices_config[voice_name]
            audio_path = config["audio_file"]
            prompt_text = config["prompt_text"]
            
            # 重新提取特征
            cached_features = self._extract_audio_features(audio_path, prompt_text)
            self._save_cached_features(voice_name, cached_features)
            
            # 更新配置
            config["has_cached_features"] = True
            config["audio_hash"] = cached_features["audio_hash"]
            self._save_config()
            
            print(f"✅ 音色 '{voice_name}' 特征刷新成功")
            return True
            
        except Exception as e:
            print(f"❌ 特征刷新失败: {e}")
            return False


# 创建全局缓存音色管理器
cached_voice_manager = CachedVoiceManager()


def use_cached_voice(voice_name: str, text: str, cosyvoice_model, cached_voice_manager=None):
    """
    使用缓存特征进行快速 TTS（零延迟特征提取）
    支持零样本音色和预训练音色
    
    Args:
        voice_name: 音色名称
        text: 要合成的文本
        cosyvoice_model: CosyVoice 模型实例
        cached_voice_manager: 缓存管理器实例
    
    Returns:
        音频生成器
    """
    # 优先使用零样本音色的缓存特征
    cached_features = cached_voice_manager.get_cached_features(voice_name) if cached_voice_manager else None
    
    # 如果没有零样本缓存，再尝试预训练音色
    if not cached_features:
        voice_dir = Path("voice")
        if voice_dir.exists() and (voice_dir / f"{voice_name}.pt").exists():
            print(f"🎯 使用预训练音色: {voice_name}")
            
            # 检查预训练音色是否已缓存
            cache_key = f"pretrained_{voice_name}"
            if cached_voice_manager and hasattr(cached_voice_manager, 'pretrained_cache') and cache_key in cached_voice_manager.pretrained_cache:
                print(f"⚡ 使用预训练音色缓存: {voice_name}")
                cached_embeddings = cached_voice_manager.pretrained_cache[cache_key]
            else:
                # 首次加载，缓存预训练音色数据
                print(f"🔄 首次加载预训练音色: {voice_name}")
                try:
                    pt_file = voice_dir / f"{voice_name}.pt"
                    pt_data = torch.load(pt_file, map_location='cpu')
                    
                    # 提取并缓存embedding数据
                    cached_embeddings = {}
                    if "llm_embedding" in pt_data:
                        cached_embeddings["llm_embedding"] = pt_data["llm_embedding"]
                    if "flow_embedding" in pt_data:
                        cached_embeddings["flow_embedding"] = pt_data["flow_embedding"]
                    
                    # 缓存起来
                    if cached_voice_manager and hasattr(cached_voice_manager, 'pretrained_cache'):
                        cached_voice_manager.pretrained_cache[cache_key] = cached_embeddings
                        print(f"✅ 预训练音色已缓存: {list(cached_embeddings.keys())}")
                    
                except Exception as e:
                    print(f"❌ 预训练音色加载失败: {e}")
                    cached_embeddings = None
            
            if cached_embeddings:
                try:
                    # 获取默认音色列表
                    default_voices = cosyvoice_model.list_available_spks()
                    default_spk = default_voices[0] if default_voices else "中文女"
                    
                    # 先用默认音色获取基础的模型输入
                    model_input = cosyvoice_model.frontend.frontend_sft(text, default_spk)
                    
                    # 覆盖预训练特征
                    for key, value in cached_embeddings.items():
                        model_input[key] = value
                    
                    print(f"✅ 预训练音色特征应用完成")
                    
                    # 使用更新后的模型输入生成音频
                    return cosyvoice_model.model.tts(**model_input, stream=True)
                    
                except Exception as e:
                    print(f"❌ 预训练音色生成失败: {e}")
                    import traceback
                    traceback.print_exc()
    
    if cached_features:
        print(f"🚀 使用缓存特征，跳过特征提取延迟")
        
        # 使用缓存的特征进行快速推理
        tts_text_token, tts_text_token_len = cosyvoice_model.frontend._extract_text_token(text)
        
        # 构建模型输入（使用预提取的特征）
        model_input = {
            'prompt_text': cached_features['prompt_text_token'], 
            'prompt_text_len': cached_features['prompt_text_token_len'],
            'llm_prompt_speech_token': cached_features['speech_token'], 
            'llm_prompt_speech_token_len': cached_features['speech_token_len'],
            'flow_prompt_speech_token': cached_features['speech_token'], 
            'flow_prompt_speech_token_len': cached_features['speech_token_len'],
            'prompt_speech_feat': cached_features['speech_feat'], 
            'prompt_speech_feat_len': cached_features['speech_feat_len'],
            'llm_embedding': cached_features['embedding'],
            'flow_embedding': cached_features['embedding'],
            'text': tts_text_token, 
            'text_len': tts_text_token_len
        }
        
        # 直接调用模型生成，跳过特征提取
        return cosyvoice_model.model.tts(**model_input, stream=True)
    
    else:
        print(f"⚠️ 无缓存特征，使用标准模式（会有1-2秒延迟）")
        
        # 回退到标准模式
        voice_info = cached_voice_manager.get_voice_info(voice_name)
        if not voice_info:
            raise ValueError(f"音色 '{voice_name}' 不存在")
        
        # 加载音频并进行标准推理
        sys.path.append('third_party/Matcha-TTS')
        from cosyvoice.utils.file_utils import load_wav
        
        prompt_speech_16k = load_wav(voice_info["audio_file"], 16000)
        
        return cosyvoice_model.inference_zero_shot(
            text,
            voice_info["prompt_text"], 
            prompt_speech_16k,
            stream=True
        )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="缓存音色管理工具")
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # 添加音色
    add_parser = subparsers.add_parser("add", help="添加新音色")
    add_parser.add_argument("name", help="音色名称")
    add_parser.add_argument("audio", help="音频文件路径")
    add_parser.add_argument("text", help="音频对应文本")
    add_parser.add_argument("--desc", default="", help="音色描述")
    
    # 删除音色
    remove_parser = subparsers.add_parser("remove", help="删除音色")
    remove_parser.add_argument("name", help="音色名称")
    
    # 列出音色
    list_parser = subparsers.add_parser("list", help="列出所有音色")
    
    # 刷新特征
    refresh_parser = subparsers.add_parser("refresh", help="重新提取特征")
    refresh_parser.add_argument("name", help="音色名称")
    
    # 测试音色
    test_parser = subparsers.add_parser("test", help="测试音色")
    test_parser.add_argument("name", help="音色名称")
    test_parser.add_argument("text", help="测试文本")
    test_parser.add_argument("--no-cache", action="store_true", help="不使用缓存特征")
    
    args = parser.parse_args()
    
    if args.command == "add":
        cached_voice_manager.add_voice(args.name, args.audio, args.text, args.desc)
    
    elif args.command == "remove":
        cached_voice_manager.remove_voice(args.name)
    
    elif args.command == "list":
        voices = cached_voice_manager.list_voices()
        if voices:
            print("🎵 可用音色:")
            for i, voice in enumerate(voices, 1):
                info = cached_voice_manager.get_voice_info(voice)
                has_cache = "✅" if info.get('has_cached_features', False) else "❌"
                print(f"   {i}. {voice} {has_cache} 缓存特征")
                print(f"      📝 文本: {info['prompt_text'][:50]}...")
                print(f"      📄 描述: {info.get('description', '无')}")
                print()
        else:
            print("📭 暂无自定义音色")
    
    elif args.command == "refresh":
        cached_voice_manager.refresh_voice_features(args.name)
    
    elif args.command == "test":
        try:
            print(f"🎵 测试音色 '{args.name}': {args.text}")
            
            # 加载模型
            if not cached_voice_manager.cosyvoice:
                print("❌ CosyVoice 模型未加载")
                exit(1)
            
            # 测试合成
            if args.no_cache:
                print("🔄 使用标准模式（不使用缓存）")
                # 实现标准模式测试
            else:
                print("🚀 使用缓存模式")
                results = list(use_cached_voice(args.name, args.text, cached_voice_manager.cosyvoice))
            
            if results:
                # 保存测试音频
                import torchaudio
                audio_tensor = results[0]['tts_speech']
                output_file = f"test_cached_{args.name}.wav"
                torchaudio.save(output_file, audio_tensor, cached_voice_manager.cosyvoice.sample_rate)
                print(f"✅ 测试完成! 音频已保存: {output_file}")
            
        except Exception as e:
            print(f"❌ 测试失败: {e}")
    
    else:
        parser.print_help()