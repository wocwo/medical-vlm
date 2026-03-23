"""
Gradio Web界面
提供友好的图形界面进行医学图像诊断
"""
import os
import argparse
from pathlib import Path
from typing import Tuple, List

import gradio as gr

# 导入模型加载器
try:
    from model_loader import MedicalVLM, load_model
except ImportError:
    from inference.model_loader import MedicalVLM, load_model


class MedicalVLMInterface:
    """医疗VLM Gradio界面"""
    
    def __init__(self, model_path: str, adapter_path: str = None, load_in_4bit: bool = False):
        self.model_path = model_path
        self.model = None
        self.load_model(adapter_path, load_in_4bit)
    
    def load_model(self, adapter_path: str = None, load_in_4bit: bool = False):
        """加载模型"""
        print(f"Loading model: {self.model_path}")
        self.model = load_model(
            model_path=self.model_path,
            adapter_path=adapter_path,
            load_in_4bit=load_in_4bit,
        )
        print("Model loaded!")
    
    def diagnose(
        self,
        image,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        """执行诊断"""
        if image is None:
            return "Please upload a medical image first."
        
        try:
            result = self.model.generate(
                image=image,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return result
        except Exception as e:
            return f"Error: {str(e)}"
    
    def create_interface(self):
        """创建Gradio界面"""
        
        # 预定义的提示词模板
        prompt_templates = {
            "Comprehensive Analysis": "Please describe this medical image in detail and provide diagnostic analysis.",
            "Image Description": "What does this medical image show? Please describe it in detail.",
            "Diagnosis Only": "Based on this medical image, what is your diagnosis?",
            "Findings Report": "Please provide a radiology findings report for this image.",
            "Abnormality Detection": "Are there any abnormalities in this image? If yes, please describe them.",
        }
        
        def apply_template(template_name):
            return prompt_templates.get(template_name, "")
        
        # 界面主题和布局
        theme = gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="sky",
        )
        
        with gr.Blocks(theme=theme, title="Medical VLM Diagnosis") as demo:
            gr.Markdown(
                """
                # 🏥 Medical VLM Diagnosis System
                
                Upload a medical image (CT, MRI, X-ray, etc.) and get AI-assisted diagnostic analysis.
                
                ⚠️ **Disclaimer**: This system is for research and educational purposes only. 
                The diagnostic results are for reference only and should not replace professional medical advice.
                """
            )
            
            with gr.Row():
                # 左侧：图像上传和参数设置
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 Upload Image")
                    image_input = gr.Image(
                        type="pil",
                        label="Medical Image",
                        height=400,
                    )
                    
                    gr.Markdown("### ⚙️ Parameters")
                    
                    template_dropdown = gr.Dropdown(
                        choices=list(prompt_templates.keys()),
                        value="Comprehensive Analysis",
                        label="Prompt Template",
                    )
                    
                    prompt_input = gr.Textbox(
                        value=prompt_templates["Comprehensive Analysis"],
                        label="Prompt",
                        lines=3,
                    )
                    
                    template_dropdown.change(
                        fn=apply_template,
                        inputs=template_dropdown,
                        outputs=prompt_input,
                    )
                    
                    with gr.Accordion("Advanced Settings", open=False):
                        max_tokens_slider = gr.Slider(
                            minimum=128,
                            maximum=2048,
                            value=512,
                            step=64,
                            label="Max New Tokens",
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.5,
                            value=0.7,
                            step=0.1,
                            label="Temperature",
                        )
                        top_p_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.9,
                            step=0.05,
                            label="Top-p",
                        )
                    
                    submit_btn = gr.Button("🚀 Generate Diagnosis", variant="primary")
                    clear_btn = gr.Button("🔄 Clear")
                
                # 右侧：结果显示
                with gr.Column(scale=1):
                    gr.Markdown("### 📋 Diagnostic Report")
                    output_text = gr.Textbox(
                        label="Result",
                        lines=20,
                        show_copy_button=True,
                    )
                    
                    # 示例图像
                    gr.Markdown("### 📚 Examples")
                    example_images = [
                        # 这里可以添加示例图像路径
                    ]
            
            # 事件绑定
            submit_btn.click(
                fn=self.diagnose,
                inputs=[
                    image_input,
                    prompt_input,
                    max_tokens_slider,
                    temperature_slider,
                    top_p_slider,
                ],
                outputs=output_text,
            )
            
            clear_btn.click(
                fn=lambda: (None, prompt_templates["Comprehensive Analysis"], ""),
                outputs=[image_input, prompt_input, output_text],
            )
            
            # 示例
            gr.Examples(
                examples=[
                    # 格式: [image_path, prompt, max_tokens, temperature, top_p]
                    [None, prompt_templates["Comprehensive Analysis"], 512, 0.7, 0.9],
                ],
                inputs=[image_input, prompt_input, max_tokens_slider, temperature_slider, top_p_slider],
                label="Example Usage",
            )
            
            gr.Markdown(
                """
                ---
                ### 💡 Usage Tips:
                1. Upload clear medical images for better results
                2. Use appropriate prompt templates for specific needs
                3. Adjust temperature for more conservative (lower) or creative (higher) outputs
                4. For CT/MRI scans, specify the view/plane if known
                """
            )
        
        return demo


def main():
    parser = argparse.ArgumentParser(description="Launch Medical VLM Gradio Interface")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to LoRA adapter")
    parser.add_argument("--load_in_4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--share", action="store_true", help="Create public link")
    
    args = parser.parse_args()
    
    # 创建界面
    interface = MedicalVLMInterface(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    
    demo = interface.create_interface()
    
    # 启动
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
