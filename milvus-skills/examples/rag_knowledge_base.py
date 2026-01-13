"""
示例 2: RAG 知识库

展示如何创建一个用于 RAG 应用的知识库 Collection。
"""

import sys
sys.path.insert(0, '../scripts')

from scripts.milvus_builder import MilvusCollectionBuilder, PresetScene
from pymilvus import MilvusClient


def example_rag_basic():
    """示例 1: 基础 RAG 知识库"""
    print("\n" + "=" * 60)
    print("示例 1: 创建基础 RAG 知识库")
    print("=" * 60)

    builder = MilvusCollectionBuilder()

    result = builder.create_from_preset(
        collection_name="rag_kb",
        scene=PresetScene.RAG,
    )

    if result["status"] == "success":
        print(f"\n✅ RAG 知识库 '{result['collection_name']}' 创建成功！")
        print(f"\n配置:")
        print(f"  相似度: {result['config']['metric_type']}")
        print(f"  索引: {result['config']['index_type']}")
        print(f"  动态字段: {result['config']['enable_dynamic']}")
        print(f"  默认字段: {', '.join(result['config']['default_fields'])}")

    return result


def example_rag_with_data():
    """示例 2: 创建 RAG 知识库并插入数据"""
    print("\n" + "=" * 60)
    print("示例 2: 创建 RAG 知识库并插入示例数据")
    print("=" * 60)

    # 创建 Collection
    builder = MilvusCollectionBuilder()
    result = builder.create_from_preset(
        collection_name="rag_kb_with_data",
        scene=PresetScene.RAG,
    )

    if result["status"] != "success":
        print(f"\n❌ 创建失败: {result.get('error')}")
        return

    print(f"\n✅ Collection 创建成功")

    # 插入示例数据
    client = MilvusClient(uri="http://localhost:19530")

    # 模拟的文档数据（实际使用时需要用真实的 embedding）
    demo_data = [
        {
            "id": 1,
            "text": "Milvus 是一个高性能向量数据库",
            "metadata": '{"source": "docs", "category": "intro"}',
            "vector": [0.1] * 1536,  # 示例向量，实际使用时需要真实的 embedding
        },
        {
            "id": 2,
            "text": "向量搜索是 AI 应用的核心技术",
            "metadata": '{"source": "blog", "category": "tutorial"}',
            "vector": [0.2] * 1536,
        },
    ]

    try:
        insert_result = client.insert(
            collection_name="rag_kb_with_data",
            data=demo_data
        )
        print(f"✅ 插入 {len(demo_data)} 条数据成功")
    except Exception as e:
        print(f"⚠️  插入数据失败（需要正确的向量）: {e}")

    return result


def example_rag_with_bge_model():
    """示例 3: 使用 BGE-M3 模型的 RAG 知识库"""
    print("\n" + "=" * 60)
    print("示例 3: 使用 BGE-M3 创建 RAG 知识库")
    print("=" * 60)

    builder = MilvusCollectionBuilder()

    result = builder.create_from_preset(
        collection_name="rag_kb_bge",
        scene=PresetScene.RAG,
        embedding_model="bge-m3",  # BGE-M3: 1024维，支持多语言
    )

    if result["status"] == "success":
        print(f"\n✅ RAG 知识库创建成功")
        print(f"  模型: {result['model']['name']}")
        print(f"  维度: {result['model']['dim']}")
        print(f"\n适用场景:")
        print(f"  - 多语言文档检索")
        print(f"  - 企业知识库")
        print(f"  - 跨语言问答")

    return result


def example_rag_search_demo():
    """示例 4: RAG 搜索演示"""
    print("\n" + "=" * 60)
    print("示例 4: RAG 搜索流程演示")
    print("=" * 60)

    # 创建 Collection
    builder = MilvusCollectionBuilder()
    result = builder.create_from_preset(
        collection_name="rag_demo_search",
        scene=PresetScene.RAG,
    )

    if result["status"] != "success":
        print(f"\n❌ 创建失败: {result.get('error')}")
        return

    print(f"\n✅ Collection 创建成功")

    # 演示搜索代码（需要真实的向量才能执行）
    print(f"\n生成搜索代码示例:")
    print("-" * 60)

    search_code = f'''from pymilvus import MilvusClient

# 连接 Milvus
client = MilvusClient(uri="http://localhost:19530")

# 准备查询向量（实际使用时需要用真实的 embedding）
query_vector = [0.1] * {result['model']['dim']}

# 执行搜索
results = client.search(
    collection_name="rag_demo_search",
    data=[query_vector],
    limit=5,  # 返回 top 5
    output_fields=["text", "metadata"],  # 返回的字段
)

# 处理结果
for i, result in enumerate(results[0]):
    print(f"结果 {{i+1}}:")
    print(f"  距离: {{result['distance']}}")
    print(f"  文本: {{result['entity']['text']}}")
    print(f"  元数据: {{result['entity']['metadata']}}")
'''

    print(search_code)
    print("-" * 60)

    return result


def example_rag_natural_language():
    """示例 5: 使用自然语言创建 RAG 知识库"""
    print("\n" + "=" * 60)
    print("示例 5: 自然语言创建 RAG 知识库")
    print("=" * 60)

    from scripts.intent_parser import IntentParser

    # 用户输入
    user_inputs = [
        "帮我建一个RAG知识库",
        "我要做知识库问答，用BGE模型",
        "create a RAG knowledge base for my documents",
    ]

    parser = IntentParser()
    builder = MilvusCollectionBuilder()

    for user_input in user_inputs:
        print(f"\n用户输入: {user_input}")

        # 解析意图
        intent = parser.parse(user_input)

        print(f"解析场景: {intent['scene']}")
        print(f"解析模型: {intent['embedding_model']}")
        print(f"置信度: {intent['confidence']:.0%}")

        # 创建 Collection（实际运行时取消注释）
        # collection_name = f"rag_demo_{hash(user_input) % 10000}"
        # result = builder.create_from_intent(
        #     collection_name=collection_name,
        #     **intent
        # )
        # print(f"创建结果: {result['status']}")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Milvus Collection Builder - RAG 知识库示例")
    print("=" * 60)
    print("\n⚠️  请确保 Milvus 服务正在运行")

    try:
        # 运行示例
        example_rag_basic()
        # example_rag_with_data()
        # example_rag_with_bge_model()
        # example_rag_search_demo()
        # example_rag_natural_language()

    except Exception as e:
        print(f"\n❌ 错误: {e}")
        print("\n提示: 请确保 Milvus 服务正在运行")
