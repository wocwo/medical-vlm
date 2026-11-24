#!/usr/bin/env python3
"""
构建医学知识库和向量索引
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from rag.rag_engine import create_default_knowledge_base
from rag.vector_store import MedicalVectorStore, create_vector_store


def load_medical_textbooks(textbook_dir: str) -> List[Dict]:
    """
    从医学教材目录加载文本
    
    支持的格式:
    - .txt: 纯文本文件
    - .json: JSON格式 [{"content": "...", "metadata": {...}}, ...]
    - .jsonl: JSON Lines格式
    - .md: Markdown文件
    """
    documents = []
    textbook_path = Path(textbook_dir)
    
    if not textbook_path.exists():
        print(f"目录不存在: {textbook_dir}")
        return documents
    
    print(f"扫描目录: {textbook_dir}")
    
    for file_path in textbook_path.rglob("*"):
        if not file_path.is_file():
            continue
        
        try:
            if file_path.suffix == ".json":
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        documents.extend(data)
                    else:
                        documents.append(data)
                        
            elif file_path.suffix == ".jsonl":
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            documents.append(json.loads(line))
                            
            elif file_path.suffix in [".txt", ".md"]:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # 分割成段落
                    paragraphs = [p.strip() for p in content.split("\n\n") if len(p.strip()) > 50]
                    for i, para in enumerate(paragraphs):
                        documents.append({
                            "content": para,
                            "metadata": {
                                "source": file_path.name,
                                "file_path": str(file_path),
                                "paragraph": i + 1,
                                "type": "text"
                            }
                        })
        except Exception as e:
            print(f"读取文件失败 {file_path}: {e}")
    
    return documents


def build_from_pubmed_json(pubmed_file: str) -> List[Dict]:
    """从PubMed格式JSON构建知识库"""
    documents = []
    
    with open(pubmed_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    for article in data:
        # 组合标题和摘要
        title = article.get("title", "")
        abstract = article.get("abstract", "")
        
        if abstract:
            content = f"标题: {title}\n摘要: {abstract}"
            documents.append({
                "content": content,
                "metadata": {
                    "source": article.get("journal", "PubMed"),
                    "pmid": article.get("pmid", ""),
                    "year": article.get("year", ""),
                    "type": "literature"
                }
            })
    
    return documents


def build_from_radiopaedia(radiopaedia_file: str) -> List[Dict]:
    """从Radiopaedia案例构建知识库"""
    documents = []
    
    with open(radiopaedia_file, 'r', encoding='utf-8') as f:
        cases = json.load(f)
    
    for case in cases:
        # 组合案例信息
        title = case.get("title", "")
        presentation = case.get("presentation", "")
        findings = case.get("findings", "")
        diagnosis = case.get("diagnosis", "")
        
        content = f"""案例: {title}
临床表现: {presentation}
影像发现: {findings}
诊断: {diagnosis}"""
        
        documents.append({
            "content": content,
            "metadata": {
                "source": "Radiopaedia",
                "case_id": case.get("id", ""),
                "system": case.get("system", ""),
                "type": "case"
            }
        })
    
    return documents


def main():
    parser = argparse.ArgumentParser(description="构建医学知识库")
    parser.add_argument("--source", type=str, default="default",
                        choices=["default", "directory", "pubmed", "radiopaedia", "mixed"],
                        help="知识库来源")
    parser.add_argument("--input", type=str, help="输入文件或目录路径")
    parser.add_argument("--output_dir", type=str, default="rag/vector_store",
                        help="输出目录")
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-large-zh-v1.5",
                        help="嵌入模型")
    parser.add_argument("--backend", type=str, default="faiss",
                        choices=["faiss", "chroma"],
                        help="向量数据库后端")
    parser.add_argument("--device", type=str, default="cuda",
                        help="运行设备")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="批处理大小")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("医学知识库构建工具")
    print("=" * 60)
    print(f"来源: {args.source}")
    print(f"嵌入模型: {args.embedding_model}")
    print(f"向量后端: {args.backend}")
    print("=" * 60)
    
    documents = []
    
    # 收集文档
    if args.source == "default":
        # 创建默认知识库并加载
        kb_path = "rag/knowledge_base/medical_kb.json"
        create_default_knowledge_base(kb_path)
        with open(kb_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
            
    elif args.source == "directory":
        if not args.input:
            print("错误: --input 参数是必需的 (当使用directory来源时)")
            sys.exit(1)
        documents = load_medical_textbooks(args.input)
        
    elif args.source == "pubmed":
        if not args.input:
            print("错误: --input 参数是必需的 (当使用pubmed来源时)")
            sys.exit(1)
        documents = build_from_pubmed_json(args.input)
        
    elif args.source == "radiopaedia":
        if not args.input:
            print("错误: --input 参数是必需的 (当使用radiopaedia来源时)")
            sys.exit(1)
        documents = build_from_radiopaedia(args.input)
        
    elif args.source == "mixed":
        # 默认知识库 + 自定义目录
        kb_path = "rag/knowledge_base/medical_kb.json"
        create_default_knowledge_base(kb_path)
        with open(kb_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        if args.input:
            custom_docs = load_medical_textbooks(args.input)
            documents.extend(custom_docs)
    
    if not documents:
        print("错误: 没有加载到任何文档")
        sys.exit(1)
    
    print(f"\n共加载 {len(documents)} 条文档")
    
    # 创建向量存储
    print("\n创建向量索引...")
    store = MedicalVectorStore(
        store_path=args.output_dir,
        embedding_model=args.embedding_model,
        device=args.device,
        backend=args.backend,
    )
    
    # 分批添加文档
    batch_size = args.batch_size
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i + batch_size]
        store.add_documents(batch)
        print(f"已处理: {min(i + batch_size, len(documents))}/{len(documents)}")
    
    # 保存
    store.save()
    
    # 显示统计
    stats = store.get_stats()
    print("\n" + "=" * 60)
    print("构建完成!")
    print("=" * 60)
    print(f"总文档数: {stats['total_documents']}")
    print(f"向量维度: {stats['embedding_dim']}")
    print(f"存储路径: {stats['store_path']}")
    print("\n使用方法:")
    print(f"  在推理时添加: --rag_enabled --rag_store {args.output_dir}")


if __name__ == "__main__":
    main()
