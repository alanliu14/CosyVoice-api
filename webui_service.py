#!/usr/bin/env python3
"""
CosyVoice WebUI服务
简化版WebUI，专注核心功能
"""

import os
import sys
import gradio as gr
import argparse
import subprocess
import signal
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{ROOT_DIR}/third_party/Matcha-TTS')

class CosyVoiceWebUI:
    def __init__(self, model_dir="pretrained_models/CosyVoice2-0.5B"):
        self.model_dir = model_dir
        self.api_process = None
        self.api_port = 8080
        self.check_api_service()
    
    def check_api_service(self):
        """检查API服务是否运行"""
        import requests
        try:
            response = requests.get(f"http://localhost:{self.api_port}/", timeout=2)
            if response.status_code == 200:
                print("✅ API服务已运行")
                return True
        except:
            print("⚠️ API服务未运行，WebUI将尝试启动")
            return False
        return False
    
    def start_api_service(self):
        """启动API服务"""
        try:
            cmd = [
                "python3.10", "api_service.py", 
                "--host", "0.0.0.0", 
                "--port", str(self.api_port),
                "--model_dir", self.model_dir
            ]
            
            self.api_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid  # 创建新的进程组
            )
            
            print(f"🚀 API服务启动中... (PID: {self.api_process.pid})")
            
            # 等待服务启动
            import time
            for i in range(30):  # 最多等待30秒
                if self.check_api_service():
                    print("✅ API服务启动成功")
                    return True
                time.sleep(1)
            
            print("❌ API服务启动超时")
            return False
            
        except Exception as e:
            print(f"❌ API服务启动失败: {e}")
            return False
    
    def stop_api_service(self):
        """停止API服务"""
        if self.api_process:
            try:
                # 终止整个进程组
                os.killpg(os.getpgid(self.api_process.pid), signal.SIGTERM)
                self.api_process.wait(timeout=5)
                print("✅ API服务已停止")
            except Exception as e:
                print(f"⚠️ 停止API服务失败: {e}")
                try:
                    os.killpg(os.getpgid(self.api_process.pid), signal.SIGKILL)
                except:
                    pass
    
    def get_available_voices(self):
        """获取可用音色"""
        import requests
        try:
            response = requests.get(f"http://localhost:{self.api_port}/voices", timeout=5)
            if response.status_code == 200:
                data = response.json()
                voices = [voice["name"] for voice in data["voices"]]
                return voices if voices else ["请先添加音色"]
        except Exception as e:
            print(f"获取音色失败: {e}")
        return ["API服务未响应"]
    
    def tts_generate(self, text, voice_name, output_format="wav"):
        """TTS生成"""
        if not text or not voice_name or voice_name in ["请先添加音色", "API服务未响应"]:
            return None, "请输入文本并选择音色"
        
        import requests
        import tempfile
        
        try:
            # 根据输出格式选择端点
            if output_format == "sse":
                # SSE流式 - 这里简化为普通请求
                endpoint = f"http://localhost:{self.api_port}/v1/audio/speech"
            else:
                endpoint = f"http://localhost:{self.api_port}/v1/audio/speech"
            
            response = requests.post(
                endpoint,
                data={"voice_name": voice_name, "text": text},
                timeout=30
            )
            
            if response.status_code == 200:
                # 保存音频到临时文件
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    f.write(response.content)
                    temp_path = f.name
                
                # 获取性能信息
                rtf = response.headers.get("X-RTF", "N/A")
                cache_mode = response.headers.get("X-Cache-Mode", "N/A")
                
                status = f"✅ 生成成功 | RTF: {rtf} | 缓存: {cache_mode}"
                return temp_path, status
            else:
                return None, f"❌ 生成失败: {response.text}"
                
        except Exception as e:
            return None, f"❌ 请求失败: {str(e)}"
    
    def add_voice(self, voice_name, prompt_text, audio_file):
        """添加音色"""
        if not voice_name or not prompt_text or not audio_file:
            return "❌ 请填写完整信息", self.get_available_voices()
        
        import requests
        
        try:
            with open(audio_file, "rb") as f:
                files = {"audio_file": f}
                data = {
                    "voice_name": voice_name,
                    "prompt_text": prompt_text,
                    "description": f"通过WebUI添加的音色"
                }
                
                response = requests.post(
                    f"http://localhost:{self.api_port}/voices/add",
                    data=data,
                    files=files,
                    timeout=30
                )
            
            if response.status_code == 200:
                result = response.json()
                status = f"✅ {result['message']}"
                return status, self.get_available_voices()
            else:
                return f"❌ 添加失败: {response.text}", self.get_available_voices()
                
        except Exception as e:
            return f"❌ 添加失败: {str(e)}", self.get_available_voices()
    
    def get_system_info(self):
        """获取系统信息"""
        import requests
        try:
            response = requests.get(f"http://localhost:{self.api_port}/", timeout=5)
            if response.status_code == 200:
                data = response.json()
                
                info = f"""
🎯 服务状态: {data['status']}
🔧 设备: {data['hardware']['device']} ({data['hardware']['precision']})
🎵 音色数量: {data['voices']['total']} (零样本: {data['voices']['zero_shot']['total']}, 预训练: {data['voices']['pretrained']})
📊 缓存覆盖: {data['voices']['zero_shot']['cached']}/{data['voices']['zero_shot']['total']}
🚀 版本: {data['version']}
                """
                return info.strip()
        except Exception as e:
            return f"❌ 获取系统信息失败: {e}"
        
        return "API服务未响应"
    
    def create_interface(self):
        """创建Gradio界面"""
        
        with gr.Blocks(title="CosyVoice WebUI") as interface:
            gr.Markdown("# 🎵 CosyVoice WebUI")
            gr.Markdown("简化版语音合成界面 - 支持零样本克隆和预训练音色")
            
            with gr.Tab("🎵 语音合成"):
                with gr.Row():
                    with gr.Column(scale=2):
                        text_input = gr.Textbox(
                            label="📝 输入文本",
                            placeholder="请输入要合成的文本...",
                            lines=3
                        )
                        
                        voice_dropdown = gr.Dropdown(
                            label="🎭 选择音色",
                            choices=self.get_available_voices(),
                            value=None
                        )
                        
                        refresh_btn = gr.Button("🔄 刷新音色列表")
                        
                        format_radio = gr.Radio(
                            label="📁 输出格式",
                            choices=["wav", "sse"],
                            value="wav"
                        )
                        
                        generate_btn = gr.Button("🎵 生成语音")
                    
                    with gr.Column(scale=1):
                        audio_output = gr.Audio(
                            label="🔊 生成结果",
                            type="filepath"
                        )
                        
                        status_text = gr.Textbox(
                            label="📊 状态信息",
                            interactive=False
                        )
            
            with gr.Tab("🎭 音色管理"):
                with gr.Row():
                    with gr.Column():
                        new_voice_name = gr.Textbox(
                            label="🏷️ 音色名称",
                            placeholder="输入新音色的名称"
                        )
                        
                        prompt_text = gr.Textbox(
                            label="📝 参考文本",
                            placeholder="音频对应的文本内容",
                            lines=2
                        )
                        
                        audio_file = gr.File(
                            label="🎤 上传音频",
                            file_types=["audio"]
                        )
                        
                        add_voice_btn = gr.Button("➕ 添加音色")
                        
                        add_status = gr.Textbox(
                            label="📊 添加状态",
                            interactive=False
                        )
            
            with gr.Tab("📊 系统状态"):
                system_info_text = gr.Textbox(
                    label="🖥️ 系统信息",
                    interactive=False,
                    lines=8
                )
                
                refresh_info_btn = gr.Button("🔄 刷新信息")
            
            # 事件绑定
            generate_btn.click(
                fn=self.tts_generate,
                inputs=[text_input, voice_dropdown, format_radio],
                outputs=[audio_output, status_text]
            )
            
            refresh_btn.click(
                fn=self.get_available_voices,
                outputs=voice_dropdown
            )
            
            add_voice_btn.click(
                fn=self.add_voice,
                inputs=[new_voice_name, prompt_text, audio_file],
                outputs=[add_status, voice_dropdown]
            )
            
            refresh_info_btn.click(
                fn=self.get_system_info,
                outputs=system_info_text
            )
            
            # 启动时加载系统信息
            interface.load(
                fn=self.get_system_info,
                outputs=system_info_text
            )
        
        return interface


def main():
    parser = argparse.ArgumentParser(description="CosyVoice WebUI服务")
    parser.add_argument("--host", default="0.0.0.0", help="WebUI host")
    parser.add_argument("--port", type=int, default=7860, help="WebUI port")
    parser.add_argument("--model_dir", default="pretrained_models/CosyVoice2-0.5B", help="模型目录")
    parser.add_argument("--api_port", type=int, default=8080, help="API服务端口")
    parser.add_argument("--share", action="store_true", help="创建公共链接")
    
    args = parser.parse_args()
    
    print(f"""
🎮 CosyVoice WebUI启动中...
🌐 WebUI地址: http://{args.host}:{args.port}
🔗 API地址: http://localhost:{args.api_port}
""")
    
    # 创建WebUI实例
    webui = CosyVoiceWebUI(args.model_dir)
    webui.api_port = args.api_port
    
    # 检查并启动API服务
    if not webui.check_api_service():
        print("🚀 启动API服务...")
        if not webui.start_api_service():
            print("❌ API服务启动失败，WebUI可能无法正常工作")
    
    # 创建并启动界面
    interface = webui.create_interface()
    
    try:
        interface.launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            show_error=True,
            quiet=False
        )
    except KeyboardInterrupt:
        print("\n🛑 正在关闭WebUI...")
    finally:
        # 清理资源
        webui.stop_api_service()
        print("✅ WebUI已关闭")


if __name__ == "__main__":
    main()