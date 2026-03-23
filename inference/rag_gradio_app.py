"""
RAG增强的Gradio Web界面
"""
import os
import argparse
from pathlib import Path
from typing import Tuple, List
import json

import gradio as gr

# 导入RAG模型
try:
    from rag_model import RAGMedicalVLM, load_rag_model
except ImportError:
    from inference.rag_model import RAGMedicalVLM, load_rag_model


class RAGMedicalVLMInterface:
    """RAG增强的医疗VLM Gradio界面"""
    
    def __init__(
        self,
        model_path: str,
        adapter_path: str = None,
        rag_enabled: bool = True,
        rag_store_path: str = "rag/vector_store/medical_kb",
        load_in_4bit: bool = False,
    ):
        self.model_path = model_path
        self.model = None
        self.rag_enabled = rag_enabled
        self.load_model(adapter_path, rag_enabled, rag_store_path, load_in_4bit)
    
    def load_model(self, adapter_path: str, rag_enabled: bool, rag_store_path: str, load_in_4bit: bool):
        """加载模型"""
        print(f"Loading model: {self.model_path}")
        print(f"RAG enabled: {rag_enabled}")
        if rag_enabled:
            print(f"RAG store: {rag_store_path}")
        
        self.model = load_rag_model(
            model_path=self.model_path,
            adapter_path=adapter_path,
            rag_enabled=rag_enabled,
            rag_store_path=rag_store_path,
            load_in_4bit=load_in_4bit,
        )
        print("Model loaded successfully!")
    
    def diagnose(
        self,
        image,
        prompt: str,
        use_rag: bool,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ):
        """执行诊断"""
        if image is None:
            return "Please upload a medical image first.", "", ""
        
        try:
            # 临时设置RAG状态
            original_rag_state = self.model.rag_enabled
            self.model.rag_enabled = use_rag and self.rag_enabled
            
            try:
                result = self.model.diagnose_with_rag(
                    image=image,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    return_rag_info=True,
                )
            finally:
                self.model.rag_enabled = original_rag_state
            
            # 构建参考信息展示
            rag_info_text = ""
            if result.get("rag_info") and result["rag_info"].get("references"):
                refs = result["rag_info"]["references"]
                rag_info_text = f"## 参考医学知识 ({len(refs)} 条)\n\n"
                for ref in refs:
                    rag_info_text += f"**来源**: {ref['source']} (相似度: {ref['similarity']})\n"
                    rag_info_text += f"> {ref['content']}\n\n"
            else:
                rag_info_text = "未使用RAG知识库或没有检索到相关信息。"
            
            # 提示词信息
            prompt_info = f"{'使用RAG增强提示词' if result.get('rag_enabled') else '使用原始提示词'}:\n\n{result['prompt_used'][:500]}..."
            
            return result["diagnosis"], rag_info_text, prompt_info
            
        except Exception as e:
            return f"Error: {str(e)}", "", ""
    
    def query_knowledge_base(self, query: str, top_k: int = 5):
        """查询知识库"""
        if not self.rag_enabled or self.model.rag_engine is None:
            return "RAG功能未启用或知识库未加载。"
        
        try:
            results = self.model.rag_engine.retrieve(query=query, top_k=top_k)
            
            if not results:
                return "未找到相关知识。"
            
            output = f"## 查询: {query}\n\n找到 {len(results)} 条相关知识:\n\n"
            for doc in results:
                output += f"### [{doc['rank']}] 相似度: {doc['score']:.3f}\n"
                output += f"**内容**: {doc['content'][:300]}...\n"
                output += f"**来源**: {doc.get('metadata', {}).get('source', 'Unknown')}\n\n"
            
            return output
            
        except Exception as e:
            return f"查询失败: {str(e)}"
    
    def get_system_info(self):
        """获取系统信息"""
        info = self.model.get_system_info()
        
        output = f"""## 系统信息

### VLM模型
- 路径: {info.get('vlm_model', 'Unknown')}

### RAG状态
- 启用: {'是' if info.get('rag_enabled') else '否'}
"""
        
        if info.get('rag_status'):
            rag_status = info['rag_status']
            output += f"""
### 知识库
- 状态: {rag_status.get('status', 'Unknown')}
- 文档数: {rag_status.get('total_documents', 0)}
- 向量维度: {rag_status.get('embedding_dim', 'Unknown')}
- 存储路径: {rag_status.get('store_path', 'Unknown')}
- 嵌入模型: {rag_status.get('embedding_model', 'Unknown')}
"""
        
        return output
    
    def create_interface(self):
        """创建Gradio界面"""
        
        # 预定义的提示词模板
        prompt_templates = {
            "Comprehensive Analysis": "请详细描述这张医学图像，并给出诊断分析。",
            "Image Description": "这张医学图像显示了什么？请详细描述。",
            "Diagnosis Only": "根据这张医学图像，你的诊断是什么？",
            "Findings Report": "请提供这张影像的放射学发现报告。",
            "Abnormality Detection": "这张图像中有异常吗？如果有，请描述。",
            "Differential Diagnosis": "基于这张图像，请给出鉴别诊断。",
        }
        
        def apply_template(template_name):
            return prompt_templates.get(template_name, "")
        
        # 界面主题
        theme = gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="sky",
        )
        
        with gr.Blocks(theme=theme, title="RAG Medical VLM") as demo:
            gr.Markdown(
                """
                # 🏥 RAG增强医疗VLM诊断系统
                
                结合医学知识库的AI影像诊断系统，提供专业、有据可依的诊断分析。
                
                ⚠️ **免责声明**: 本系统仅供研究和教育使用，诊断结果仅供参考，请以专业医生意见为准。
                """
            )
            
            with gr.Tabs():
                # Tab 1: 诊断界面
                with gr.TabItem("🩺 影像诊断"):
                    with gr.Row():
                        # 左侧：输入区域
                        with gr.Column(scale=1):
                            gr.Markdown("### 📤 上传医学影像")
                            image_input = gr.Image(
                                type="pil",
                                label="医学影像",
                                height=400,
                            )
                            
                            gr.Markdown("### ⚙️ 诊断设置")
                            
                            template_dropdown = gr.Dropdown(
                                choices=list(prompt_templates.keys()),
                                value="Comprehensive Analysis",
                                label="提示词模板",
                            )
                            
                            prompt_input = gr.Textbox(
                                value=prompt_templates["Comprehensive Analysis"],
                                label="提示词",
                                lines=3,
                            )
                            
                            template_dropdown.change(
                                fn=apply_template,
                                inputs=template_dropdown,
                                outputs=prompt_input,
                            )
                            
                            # RAG开关
                            use_rag_checkbox = gr.Checkbox(
                                value=self.rag_enabled,
                                label="使用RAG知识库增强",
                                info="启用后将检索相关医学知识辅助诊断",
                            )
                            
                            with gr.Accordion("高级设置", open=False):
                                max_tokens_slider = gr.Slider(
                                    minimum=128, maximum=2048,
                                    value=512, step=64,
                                    label="最大生成Token数",
                                )
                                temperature_slider = gr.Slider(
                                    minimum=0.1, maximum=1.5,
                                    value=0.7, step=0.1,
                                    label="温度 (创造性)",
                                )
                                top_p_slider = gr.Slider(
                                    minimum=0.1, maximum=1.0,
                                    value=0.9, step=0.05,
                                    label="Top-p (采样范围)",
                                )
                            
                            diagnose_btn = gr.Button("🚀 生成诊断报告", variant="primary")
                            clear_btn = gr.Button("🔄 清除")
                        
                        # 右侧：结果区域
                        with gr.Column(scale=1):
                            gr.Markdown("### 📋 诊断报告")
                            diagnosis_output = gr.Markdown(
                                label="诊断结果",
                                value="诊断结果将在这里显示..."
                            )
                    
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### 📚 RAG检索到的参考知识")
                            rag_info_output = gr.Markdown(
                                value="启用RAG后将显示检索到的医学知识..."
                            )
                        
                        with gr.Column():
                            gr.Markdown("### 📝 实际使用的提示词")
                            prompt_info_output = gr.Markdown(
                                value="提示词信息将在这里显示..."
                            )
                    
                    # 事件绑定
                    diagnose_btn.click(
                        fn=self.diagnose,
                        inputs=[
                            image_input,
                            prompt_input,
                            use_rag_checkbox,
                            max_tokens_slider,
                            temperature_slider,
                            top_p_slider,
                        ],
                        outputs=[diagnosis_output, rag_info_output, prompt_info_output],
                    )
                    
                    clear_btn.click(
                        fn=lambda: (None, prompt_templates["Comprehensive Analysis"], "诊断结果将在这里显示...", "启用RAG后将显示检索到的医学知识...", "提示词信息将在这里显示..."),
                        outputs=[image_input, prompt_input, diagnosis_output, rag_info_output, prompt_info_output],
                    )
                
                # Tab 2: 知识库查询
                with gr.TabItem("🔍 知识库查询"):
                    with gr.Row():
                        with gr.Column():
                            kb_query_input = gr.Textbox(
                                label="查询内容",
                                placeholder="输入医学关键词或症状，如：脑出血CT表现",
                                lines=2,
                            )
                            kb_top_k = gr.Slider(
                                minimum=1, maximum=10,
                                value=5, step=1,
                                label="返回结果数",
                            )
                            kb_query_btn = gr.Button("查询知识库", variant="primary")
                        
                        with gr.Column():
                            kb_result_output = gr.Markdown(
                                label="查询结果",
                                value="查询结果将在这里显示..."
                            )
                    
                    kb_query_btn.click(
                        fn=self.query_knowledge_base,
                        inputs=[kb_query_input, kb_top_k],
                        outputs=kb_result_output,
                    )
                
                # Tab 3: 系统信息
                with gr.TabItem("ℹ️ 系统信息"):
                    system_info_btn = gr.Button("刷新系统信息")
                    system_info_output = gr.Markdown()
                    
                    system_info_btn.click(
                        fn=self.get_system_info,
                        outputs=system_info_output,
                    )
                    
                    # 初始加载
                    demo.load(fn=self.get_system_info, outputs=system_info_output)
            
            gr.Markdown(
                """
                ---
                ### 💡 使用提示
                1. **上传清晰的医学影像** (CT/MRI/X-ray/超声等)
                2. **启用RAG** 可以获得更专业、有据可依的诊断分析
                3. **调整温度参数**: 较低值(0.3-0.5)获得更保守的诊断，较高值(0.7-1.0)获得更详细的分析
                4. **使用知识库查询** 可以单独检索医学知识，无需上传图像
                
                ### 🔧 技术说明
                - VLM模型: Qwen2.5-VL (7B或更大)
                - RAG嵌入: BAAI/bge-large-zh-v1.5
                - 知识库: 医学影像诊断指南、病例资料
                """
            )
        
        return demo


def main():
    parser = argparse.ArgumentParser(description="Launch RAG Medical VLM Gradio Interface")
    parser.add_argument("--model_path", type=str, required=True, help="Model path")
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter path")
    parser.add_argument("--rag_enabled", action="store_true", default=True, help="Enable RAG")
    parser.add_argument("--rag_store_path", type=str, default="rag/vector_store/medical_kb", help="RAG store path")
    parser.add_argument("--load_in_4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--share", action="store_true", help="Create public link")
    
    args = parser.parse_args()
    
    # 创建界面
    interface = RAGMedicalVLMInterface(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        rag_enabled=args.rag_enabled,
        rag_store_path=args.rag_store_path,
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
