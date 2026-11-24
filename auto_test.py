#!/usr/bin/env python3
"""
自动RAG医疗VLM测试
"""
import requests
import json

API_URL = "http://localhost:8081"

def test_all():
    print("=" * 60)
    print("RAG医疗VLM自动测试")
    print("=" * 60)
    
    # 1. 健康检查
    print("\n✅ 1. 服务健康检查")
    r = requests.get(f"{API_URL}/health")
    data = r.json()
    print(f"   状态: {data['status']}")
    print(f"   RAG知识库: {data['knowledge_base']['total_documents']} 条文档")
    
    # 2. 知识库问答测试
    print("\n✅ 2. 医学知识库问答测试")
    questions = [
        "脑出血CT表现",
        "肺结节恶性概率", 
        "肝血管瘤特征"
    ]
    
    for q in questions:
        print(f"\n   问题: {q}")
        r = requests.post(f"{API_URL}/rag/query", json={"query": q, "top_k": 2})
        result = r.json()
        if result.get("success"):
            for doc in result["results"][:2]:
                print(f"   → {doc['metadata']['source']} (相似度: {doc['score']:.3f})")
    
    # 3. 图像诊断测试 (RAG vs 无RAG)
    print("\n✅ 3. 医学图像诊断测试")
    
    # 使用测试图像
    import os
    test_img = "test_ct.jpg"
    if os.path.exists(test_img):
        print(f"\n   图像: {test_img}")
        
        # 不使用RAG
        print("\n   3.1 不使用RAG:")
        with open(test_img, "rb") as f:
            r = requests.post(
                f"{API_URL}/diagnose",
                files={"image": f},
                data={"prompt": "请分析这张CT图像", "use_rag": "false"}
            )
        result = r.json()
        if result.get("success"):
            print(f"   诊断: {result['diagnosis'][:200]}...")
        
        # 使用RAG
        print("\n   3.2 使用RAG增强:")
        with open(test_img, "rb") as f:
            r = requests.post(
                f"{API_URL}/diagnose",
                files={"image": f},
                data={"prompt": "请分析这张CT图像并给出诊断意见", "use_rag": "true"}
            )
        result = r.json()
        if result.get("success"):
            print(f"   诊断: {result['diagnosis'][:200]}...")
            if result.get("rag_info"):
                print(f"   参考知识: {result['rag_info']['references_used']} 条")
                for ref in result["rag_info"]["references"]:
                    print(f"     • {ref['source']}")
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)

if __name__ == "__main__":
    test_all()
