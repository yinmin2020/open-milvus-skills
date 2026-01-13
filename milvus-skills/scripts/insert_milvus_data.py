#!/usr/bin/env python3
# 将 Milvus 概念数据插入到 rag_kb collection
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from pymilvus import connections, Collection, utility, FieldSchema, CollectionSchema, DataType

# 加载环境变量
load_dotenv()

print("=" * 60)
print("Milvus 概念数据插入脚本")
print("=" * 60)

# 1. 连接 Milvus
print("\n[1/6] 连接 Milvus...")
try:
    connections.connect(
        alias="default",
        host="localhost",
        port="19530",
        timeout=30
    )
    print(f"✓ 连接成功，版本: {utility.get_server_version()}")
except Exception as e:
    print(f"✗ 连接失败: {e}")
    exit(1)

# 2. 检查并创建 collection
collection_name = "rag_kb"

# 如果 collection 已存在，删除并重建
if utility.has_collection(collection_name):
    print(f"\n[2/6] Collection '{collection_name}' 已存在，删除后重建...")
    utility.drop_collection(collection_name)
else:
    print(f"\n[2/6] 创建新的 collection '{collection_name}'...")

# 定义 schema
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=1536),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
    FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535)
]

schema = CollectionSchema(fields=fields, description="Milvus RAG 知识库")
collection = Collection(name=collection_name, schema=schema)
print(f"✓ Collection '{collection_name}' 创建成功")

# 3. 加载文档
print(f"\n[3/6] 加载文档...")
loader = TextLoader("milvus_concepts.md", encoding="utf-8")
documents = loader.load()
print(f"✓ 成功加载 {len(documents)} 个文档")

# 4. 文档切块
print(f"\n[4/6] 文档切块...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]
)
docs = text_splitter.split_documents(documents)
print(f"✓ 文档切分为 {len(docs)} 块")

# 5. 生成 embeddings
print(f"\n[5/6] 生成 embeddings...")
embeddings = OpenAIEmbeddings(
    model="text-embedding-ada-002",
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base=os.getenv("OPENAI_BASE_URL")
)

# 生成所有文档的向量
texts = [doc.page_content for doc in docs]
vectors = embeddings.embed_documents(texts)
print(f"✓ 成功生成 {len(vectors)} 个向量，维度: {len(vectors[0])}")

# 6. 插入数据
print(f"\n[6/6] 插入数据到 Milvus...")

# 准备数据
data_texts = [doc.page_content for doc in docs]
data_vectors = vectors
data_metadata = [str(doc.metadata) for doc in docs]

# 插入
insert_result = collection.insert([data_vectors, data_texts, data_metadata])
print(f"✓ 成功插入 {len(data_texts)} 条数据")

# 创建索引
print(f"\n创建索引...")
index_params = {
    "index_type": "HNSW",
    "metric_type": "L2",
    "params": {"M": 16, "efConstruction": 256}
}
collection.create_index(field_name="vector", index_params=index_params)
print(f"✓ 索引创建成功")

# 刷新数据
collection.flush()
collection.load()

print("\n" + "=" * 60)
print("数据插入完成！")
print("=" * 60)
print(f"\nCollection 名称: {collection_name}")
print(f"总数据量: {collection.num_entities} 条")
print(f"\n测试查询：")

# 测试查询
test_query = "什么是 Milvus？"
query_vector = embeddings.embed_query(test_query)

results = collection.search(
    data=[query_vector],
    anns_field="vector",
    param={"metric_type": "L2", "params": {"ef": 20}},
    limit=3,
    output_fields=["text"]
)

print(f"问题: {test_query}\n")
for i, result in enumerate(results[0], 1):
    print(f"结果 {i} (距离: {result.distance:.4f}):")
    text = result.entity.get('text')
    if len(text) > 150:
        text = text[:150] + "..."
    print(f"  {text}\n")

print("=" * 60)
