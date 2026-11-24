#!/usr/bin/env python3
"""
RAG功能测试脚本
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rag.rag_engine import create_default_knowledge_base, MedicalRAGEngine, RAGConfig
from rag.vector_store import MedicalVectorStore


def test_knowledge_base_creation():
    """测试知识库创建"""
    print("=" * 60)
    print("测试1: 创建默认知识库")
    print("=" * 60)
    
    kb_path = "rag/knowledge_base/test_kb.json"
    result = create_default_knowledge_base(kb_path)
    
    if Path(result).exists():
        with open(result, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✓ 知识库创建成功: {len(data)} 条文档")
        print(f"  示例文档: {data[0]['content'][:100]}...")
        return True
    else:
        print("✗ 知识库创建失败")
        return False


def test_vector_store():
    """测试向量存储"""
    print("\n" + "=" * 60)
    print("测试2: 向量存储和检索")
    print("=" * 60)
    
    # 创建测试文档
    test_docs = [
        {
            "content": "脑出血在CT上表现为高密度影，CT值60-80HU，常见于基底节区。",
            "metadata": {"source": "Test", "category": "脑部"}
        },
        {
            "content": "肺结节按Lung-RADS分级，4A类恶性率5-10%，需要随访。",
            "metadata": {"source": "Test", "category": "肺部"}
        },
        {
            "content": "肝血管瘤CT增强呈快进慢出特点，MRI T2WI呈灯泡征。",
            "metadata": {"source": "Test", "category": "肝脏"}
        },
    ]
    
    # 创建向量存储
    store = MedicalVectorStore(
        store_path="rag/vector_store/test_store",
        embedding_model="BAAI/bge-small-zh",  # 使用小模型加速测试
        device="cpu",
        backend="faiss",
    )
    
    # 添加文档
    store.add_documents(test_docs)
    store.save()
    
    stats = store.get_stats()
    print(f"✓ 向量存储创建成功")
    print(f"  文档数: {stats['total_documents']}")
    print(f"  维度: {stats['embedding_dim']}")
    
    # 测试检索
    print("\n测试检索:")
    
    queries = [
        "脑出血的CT表现",
        "肺结节恶性概率",
        "肝脏肿瘤",
    ]
    
    for query in queries:
        results = store.search(query, top_k=2, threshold=0.3)
        print(f"\n  查询: '{query}'")
        if results:
            for r in results:
                print(f"    [{r['rank']}] 相似度: {r['score']:.3f} - {r['content'][:50]}...")
        else:
            print("    无匹配结果")
    
    return True


def test_rag_engine():
    """测试RAG引擎"""
    print("\n" + "=" * 60)
    print("测试3: RAG引擎")
    print("=" * 60)
    
    config = RAGConfig(enabled=True, top_k=3, threshold=0.3)
    
    try:
        engine = MedicalRAGEngine(
            vector_store_path="rag/vector_store/test_store",
            config=config,
        )
        
        summary = engine.get_knowledge_summary()
        print(f"✓ RAG引擎初始化成功")
        print(f"  状态: {summary.get('status', 'Unknown')}")
        print(f"  文档数: {summary.get('total_documents', 0)}")
        
        # 测试检索
        query = "CT显示高密度病灶"
        results = engine.retrieve(query)
        print(f"\n  测试查询: '{query}'")
        print(f"  检索到 {len(results)} 条结果")
        
        if results:
            # 测试提示词构建
            prompt = engine.build_prompt("这是什么病？", results)
            print(f"\n  生成的提示词预览:")
            print(f"  {prompt[:200]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ RAG引擎测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n")
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║                RAG功能测试                                  ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    
    import json
    
    results = []
    
    # 运行测试
    results.append(("知识库创建", test_knowledge_base_creation()))
    results.append(("向量存储", test_vector_store()))
    results.append(("RAG引擎", test_rag_engine()))
    
    # 输出结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {name}: {status}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        print("\n✓ 所有测试通过! RAG功能正常工作。")
    else:
        print("\n✗ 部分测试失败，请检查错误信息。")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    import json  # 确保在函数外也有
    sys.exit(main())
