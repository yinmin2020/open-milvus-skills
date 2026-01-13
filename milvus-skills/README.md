# Milvus Collection Builder

> 一个社区驱动的工具，帮助你用自然语言快速创建 Milvus Collection。

**声明**：本工具非官方出品，仅供学习和常见场景演示使用。

---

## 简介

Milvus Collection Builder 是一个简化 Milvus Collection 创建流程的工具。通过预定义的场景模板和自然语言意图解析，让你无需深入了解 Milvus 的 Schema、Index、Metric Type 等概念，就能快速创建标准的 Collection。

### 核心特性

- **两种 Milvus 模式**：支持本地服务器和 Milvus Lite
- **预设场景模板**：覆盖文本搜索、RAG 等常见场景
- **Embedding 集成**：支持通过 OpenAI API 生成向量
- **生成可执行代码**：总是返回可审查、可修改的 Python 代码
- **透明可控**：基于官方 PyMilvus SDK，无黑箱操作

---

## 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/your-repo/milvus-skills.git
cd milvus-skills

# 安装依赖
pip install -r requirements.txt

# 设置 OpenAI API Key（可选）
export OPENAI_API_KEY="your-api-key"
```

### 基础使用

```python
from milvus_builder import MilvusCollectionBuilder

# 使用 Milvus Lite 模式（无需安装服务器）
builder = MilvusCollectionBuilder(mode="lite")

# 创建 Collection
result = builder.create_from_preset(
    collection_name="my_docs",
    scene="text_search"
)

# 查看生成的代码
print(result["code"])
```

### 使用 Embedding

```python
# 初始化 OpenAI Embedding
builder.init_embedding()

# 创建 Collection 并插入数据
builder.create_from_preset("my_kb", scene="rag")

result = builder.embed_and_insert(
    collection_name="my_kb",
    texts=[
        "Milvus 是一个高性能向量数据库",
        "向量搜索是 AI 应用的核心技术",
    ]
)
```

---

## Milvus 连接模式

### Local 模式

连接到本地 Milvus 服务器（默认 `localhost:19530`）。

```python
builder = MilvusCollectionBuilder(mode="local")
```

**适用场景**：已有 Milvus 服务器，大规模数据

### Lite 模式

使用 Milvus Lite，数据存储在本地文件。

```python
builder = MilvusCollectionBuilder(mode="lite")
```

**适用场景**：快速测试，小规模数据，无需安装服务器

---

## 支持的场景

| 场景 | 说明 | 默认配置 |
|-----|------|---------|
| `text_search` | 文本语义搜索 | COSINE + AUTOINDEX + 动态字段 |
| `rag` | RAG 知识库 | COSINE + AUTOINDEX + 动态字段 |

---

## 项目结构

```
milvus-skills/
├── milvus_builder.py      # 核心：Collection 构建器
├── intent_parser.py        # 核心：自然语言意图解析
├── skills.md               # 详细使用说明
├── requirements.txt        # 依赖项
├── README.md              # 本文件
└── examples/              # 示例代码
    ├── basic_text_search.py
    ├── rag_knowledge_base.py
    └── __init__.py
```

---

## 使用场景

### 适合

- 快速原型开发
- 学习 Milvus 基本概念
- 常见场景的快速部署
- 作为手动配置的代码起点

### 不适合

- 生产环境性能优化
- 需要精细控制每个参数
- 复杂的业务逻辑定制
- 多向量字段、分区键等高级功能

---

## 局限性

| 限制 | 说明 |
|-----|------|
| 不支持多向量字段 | 单个 collection 的多个向量列需手动配置 |
| 不支持复杂 Schema | 嵌套字段、数组类型需查阅官方文档 |
| 不支持分区键 | Partition key 配置需手动添加 |
| 不支持高级索引调优 | HNSW 的 M/EF 参数需手动调整 |

详见 [skills.md](skills.md)

---

## 常见问题

**Q: 如何选择 Milvus 模式？**

A:
- **Local**：已有 Milvus 服务器，大规模数据
- **Lite**：快速测试，小规模数据

**Q: OpenAI API Key 如何配置？**

A: 设置环境变量 `OPENAI_API_KEY`，或调用 `builder.init_embedding(api_key="...")`

**Q: 支持哪些场景？**

A: 目前支持 2 种预设场景：文本搜索、RAG。

---

## 参考资源

- [Milvus 官方文档](https://milvus.io/docs)
- [PyMilvus API 参考](https://milvus.io/api-reference/pymilvus/v2.6.x/About.md)
- [Milvus GitHub](https://github.com/milvus-io/milvus)

---

## 许可证

MIT License - 自由使用和修改，但请注明来源。

---

## 贡献

欢迎提交 Issue 和 Pull Request！

---

**Made with ❤️ by the Milvus community**
