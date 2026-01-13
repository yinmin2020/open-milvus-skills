"""
示例 1: 基础文本语义搜索

这是一个最简单的示例，展示如何用一句话创建一个文档搜索 Collection。
"""

import sys
sys.path.insert(0, '../scripts')

from scripts.milvus_builder import MilvusCollectionBuilder
from scripts.intent_parser import IntentParser


def example_1_simple_text_search():
    """示例 1: 最简单的文本搜索"""
    print("\n" + "=" * 60)
    print("示例 1: 创建基础文档搜索 Collection")
    print("=" * 60)

    # 创建构建器
    builder = MilvusCollectionBuilder()

    # 使用预设场景创建
    result = builder.create_from_preset(
        collection_name="demo_docs",
        scene="text_search",  # 预设场景
    )

    if result["status"] == "success":
        print(f"\n✅ Collection '{result['collection_name']}' 创建成功！")
        print(f"\n生成的代码:\n")
        print("-" * 60)
        print(result["code"])
        print("-" * 60)
    else:
        print(f"\n❌ 创建失败: {result.get('error')}")


def example_2_text_search_with_custom_fields():
    """示例 2: 带自定义字段的文本搜索"""
    print("\n" + "=" * 60)
    print("示例 2: 创建带自定义字段的文档搜索 Collection")
    print("=" * 60)

    from pymilvus import DataType

    builder = MilvusCollectionBuilder()

    # 添加自定义字段
    custom_fields = [
        {"field_name": "title", "datatype": DataType.VARCHAR, "max_length": 512},
        {"field_name": "author", "datatype": DataType.VARCHAR, "max_length": 256},
        {"field_name": "created_at", "datatype": DataType.INT64},
    ]

    result = builder.create_from_preset(
        collection_name="demo_docs_with_fields",
        scene="text_search",
        custom_fields=custom_fields,
    )

    if result["status"] == "success":
        print(f"\n✅ Collection '{result['collection_name']}' 创建成功！")
        print(f"自定义字段: title, author, created_at")
        print(f"\n生成的代码:\n")
        print("-" * 60)
        print(result["code"])
        print("-" * 60)
    else:
        print(f"\n❌ 创建失败: {result.get('error')}")


def example_3_natural_language_input():
    """示例 3: 使用自然语言输入"""
    print("\n" + "=" * 60)
    print("示例 3: 使用自然语言创建 Collection")
    print("=" * 60)

    # 用户自然语言输入
    user_input = "我要做一个文档搜索系统"

    # 解析意图
    parser = IntentParser()
    intent = parser.parse(user_input)

    print(f"\n用户输入: {user_input}")
    print(f"\n解析结果:")
    print(f"  场景: {intent['scene']}")
    print(f"  模型: {intent['embedding_model']}")
    print(f"  置信度: {intent['confidence']:.0%}")

    # 创建 Collection
    builder = MilvusCollectionBuilder()
    result = builder.create_from_intent(
        collection_name="demo_nlp_docs",
        **intent
    )

    if result["status"] == "success":
        print(f"\n✅ Collection '{result['collection_name']}' 创建成功！")
    else:
        print(f"\n❌ 创建失败: {result.get('error')}")


def example_4_different_embedding_model():
    """示例 4: 使用不同的 Embedding 模型"""
    print("\n" + "=" * 60)
    print("示例 4: 使用 BGE-M3 模型创建 Collection")
    print("=" * 60)

    builder = MilvusCollectionBuilder()

    result = builder.create_from_preset(
        collection_name="demo_bge_docs",
        scene="text_search",
        embedding_model="bge-m3",  # 使用 BGE-M3 (1024维)
    )

    if result["status"] == "success":
        print(f"\n✅ Collection '{result['collection_name']}' 创建成功！")
        print(f"  模型: {result['model']['name']}")
        print(f"  维度: {result['model']['dim']}")
    else:
        print(f"\n❌ 创建失败: {result.get('error')}")


def example_5_override_config():
    """示例 5: 覆盖默认配置"""
    print("\n" + "=" * 60)
    print("示例 5: 覆盖默认配置（强一致性 + 多分片）")
    print("=" * 60)

    builder = MilvusCollectionBuilder()

    # 覆盖默认配置
    result = builder.create_from_preset(
        collection_name="demo_custom_config",
        scene="text_search",
        overrides={
            "consistency_level": "Strong",  # 强一致性
            "num_shards": 2,  # 2个分片
            "enable_dynamic": False,  # 关闭动态字段
        }
    )

    if result["status"] == "success":
        print(f"\n✅ Collection '{result['collection_name']}' 创建成功！")
        print(f"  一致性级别: Strong")
        print(f"  分片数: 2")
        print(f"  动态字段: False")
    else:
        print(f"\n❌ 创建失败: {result.get('error')}")


if __name__ == "__main__":
    # 注意：运行这些示例需要先启动 Milvus 服务
    # 如果没有本地 Milvus，可以使用 Milvus Lite：
    #   pip install pymilvus[embedded]

    print("\n" + "=" * 60)
    print("Milvus Collection Builder - 文本搜索示例")
    print("=" * 60)
    print("\n⚠️  请确保 Milvus 服务正在运行")
    print("   本地: http://localhost:19530")
    print("   或使用 Milvus Lite: pip install pymilvus[embedded]")

    try:
        # 运行示例
        example_1_simple_text_search()
        # example_2_text_search_with_custom_fields()
        # example_3_natural_language_input()
        # example_4_different_embedding_model()
        # example_5_override_config()

    except Exception as e:
        print(f"\n❌ 错误: {e}")
        print("\n提示: 请确保 Milvus 服务正在运行")
        print("      或修改代码中的连接参数")
