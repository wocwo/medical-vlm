#!/usr/bin/env python3
"""
交互式RAG医疗VLM测试工具
无需浏览器，直接在命令行进行问答测试
"""
import requests
import json
from PIL import Image
import io
import base64

API_URL = "http://localhost:8081"

class MedicalVLMTester:
    def __init__(self, api_url=API_URL):
        self.api_url = api_url
        self.check_service()
    
    def check_service(self):
        """检查服务状态"""
        try:
            r = requests.get(f"{self.api_url}/health", timeout=5)
            data = r.json()
            if data.get("status") == "healthy":
                print("✅ 服务连接成功!")
                print(f"   RAG知识库: {data['knowledge_base']['total_documents']} 条文档")
                return True
        except:
            pass
        print("❌ 服务未就绪，请确保服务已启动")
        return False
    
    def query_knowledge(self, question, top_k=3):
        """查询医学知识库"""
        print(f"\n🔍 查询知识库: {question}")
        print("-" * 50)
        
        r = requests.post(
            f"{self.api_url}/rag/query",
            json={"query": question, "top_k": top_k}
        )
        data = r.json()
        
        if not data.get("success"):
            print("查询失败")
            return
        
        results = data.get("results", [])
        print(f"找到 {len(results)} 条相关知识:\n")
        
        for i, doc in enumerate(results, 1):
            print(f"[{i}] 相似度: {doc['score']:.3f} | 来源: {doc['metadata']['source']}")
            print(f"    {doc['content'][:150]}...")
            print()
    
    def diagnose_image(self, image_path, question, use_rag=True):
        """诊断医学图像"""
        print(f"\n🩺 图像诊断: {question}")
        print(f"   图像: {image_path}")
        print(f"   RAG增强: {'开启' if use_rag else '关闭'}")
        print("-" * 50)
        
        with open(image_path, "rb") as f:
            files = {"image": f}
            data = {
                "prompt": question,
                "use_rag": str(use_rag).lower()
            }
            
            r = requests.post(
                f"{self.api_url}/diagnose",
                files=files,
                data=data
            )
        
        result = r.json()
        
        if not result.get("success"):
            print(f"❌ 诊断失败: {result.get('error')}")
            return
        
        print("✅ 诊断结果:")
        print("=" * 50)
        print(result["diagnosis"])
        print("=" * 50)
        
        if result.get("rag_info") and result["rag_info"].get("references"):
            refs = result["rag_info"]["references"]
            print(f"\n📚 参考了 {len(refs)} 条医学知识:")
            for ref in refs:
                print(f"   • {ref['source']} (相似度: {ref['similarity']})")

def main():
    print("=" * 60)
    print("  RAG医疗VLM交互式测试工具")
    print("=" * 60)
    
    tester = MedicalVLMTester()
    
    # 测试知识库问答
    print("\n" + "=" * 60)
    print("【测试1】医学知识库问答")
    print("=" * 60)
    
    test_questions = [
        "脑出血CT表现",
        "肺结节恶性概率",
        "肝血管瘤特征",
    ]
    
    for q in test_questions:
        tester.query_knowledge(q)
        input("\n按Enter继续...")
    
    # 测试图像诊断
    print("\n" + "=" * 60)
    print("【测试2】医学图像诊断")
    print("=" * 60)
    
    # 使用测试图像
    import os
    test_img = "test_ct.jpg"
    if os.path.exists(test_img):
        # 对比RAG开启/关闭
        print("\n>>> 不使用RAG:")
        tester.diagnose_image(test_img, "请分析这张CT图像", use_rag=False)
        
        input("\n按Enter查看RAG增强版本...")
        
        print("\n>>> 使用RAG增强:")
        tester.diagnose_image(test_img, "请分析这张CT图像并给出诊断意见", use_rag=True)
    else:
        print(f"测试图像不存在: {test_img}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
