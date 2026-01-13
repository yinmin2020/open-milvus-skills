"""
Milvus Collection Builder - 核心构建器

一个社区驱动的工具，帮助你快速创建标准 Milvus Collection。
非官方出品，仅供学习和常见场景演示使用。

GitHub: https://github.com/your-repo/milvus-skills
"""

import os
from typing import Dict, List, Optional, Any, Union
from enum import Enum

# PyMilvus
from pymilvus import MilvusClient, DataType

# Embedding 支持（可选）
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class MilvusMode(Enum):
    """Milvus 连接模式"""
    LOCAL = "local"          # 本地 Milvus 服务器 (localhost:19530)


class PresetScene(Enum):
    """预定义场景枚举"""
    TEXT_SEARCH = "text_search"
    RAG = "rag"


class MilvusCollectionBuilder:
    """
    Milvus Collection 构建器

    通过自然语言意图或预定义场景快速创建标准 Milvus Collection。
    """

    # 预定义场景配置
    SCENE_CONFIGS = {
        PresetScene.TEXT_SEARCH: {
            "description": "文本语义搜索",
            "metric_type": "COSINE",
            "index_type": "AUTOINDEX",
            "enable_dynamic": True,
            "consistency_level": "Bounded",
            "default_fields": ["id", "content", "vector"],
            "description_zh": "适合文档检索、语义搜索、FAQ问答",
        },
        PresetScene.RAG: {
            "description": "RAG知识库",
            "metric_type": "COSINE",
            "index_type": "AUTOINDEX",
            "enable_dynamic": True,
            "consistency_level": "Bounded",
            "default_fields": ["id", "text", "metadata", "vector"],
            "description_zh": "适合RAG应用、知识库问答、企业文档库",
        },
    }

    # Embedding 模型配置
    EMBEDDING_MODELS = {
        "openai-3-large": {
            "dim": 3072,
            "name": "text-embedding-3-large",
            "provider": "openai",
        },
        "openai-3-small": {
            "dim": 1536,
            "name": "text-embedding-3-small",
            "provider": "openai",
        },
        "openai-ada-002": {
            "dim": 1536,
            "name": "text-embedding-ada-002",
            "provider": "openai",
        },
        "bge-m3": {
            "dim": 1024,
            "name": "bge-m3",
            "provider": "huggingface",
        },
        "bge-large": {
            "dim": 1024,
            "name": "bge-large-zh-v1.5",
            "provider": "huggingface",
        },
        "e5-large": {
            "dim": 1024,
            "name": "intfloat/e5-large-v2",
            "provider": "huggingface",
        },
        "sentence-transformer": {
            "dim": 768,
            "name": "all-mpnet-base-v2",
            "provider": "huggingface",
        },
    }

    def __init__(
        self,
        uri: str = None,
        token: str = None,
    ):
        """
        初始化 Milvus 客户端

        Args:
            uri: Milvus 服务器地址，默认为 "http://localhost:19530"
            token: 连接令牌（用于云 Milvus，本地通常为 None）
        """
        self.mode = MilvusMode.LOCAL
        self.uri = uri or "http://localhost:19530"
        self.token = token
        self.client = MilvusClient(uri=self.uri, token=token)

        # Embedding 客户端（延迟初始化）
        self._openai_client = None
        self._embedding_api_key = None

    def create_from_intent(
        self,
        collection_name: str,
        scene: str,
        embedding_model: str = "openai-3-small",
        custom_fields: Optional[List[Dict]] = None,
        overrides: Optional[Dict] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        根据自然语言意图创建 Collection

        Args:
            collection_name: Collection 名称
            scene: 场景类型 (text_search, rag)
            embedding_model: Embedding 模型名称
            custom_fields: 自定义字段列表
            overrides: 覆盖默认配置
            **kwargs: 其他参数

        Returns:
            包含创建结果和生成代码的字典
        """
        # 获取场景枚举
        scene_enum = self._get_scene_enum(scene)
        config = self.SCENE_CONFIGS[scene_enum].copy()

        # 应用覆盖配置
        if overrides:
            config.update(overrides)

        # 获取模型信息
        model_info = self.EMBEDDING_MODELS.get(
            embedding_model,
            self.EMBEDDING_MODELS["openai-3-small"]
        )

        # 构建 Schema
        schema = self._build_schema(config, model_info["dim"], custom_fields)

        # 构建索引参数
        index_params = self._build_index_params(config)

        # 创建 Collection
        try:
            self.client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params,
                num_shards=config.get("num_shards", 1),
                consistency_level=config.get("consistency_level", "Bounded"),
            )

            # 生成可执行代码
            code = self._generate_code(
                collection_name=collection_name,
                config=config,
                model_info=model_info,
                custom_fields=custom_fields
            )

            return {
                "status": "success",
                "collection_name": collection_name,
                "scene": scene,
                "scene_enum": scene_enum.value,
                "config": config,
                "model": model_info,
                "code": code,
                "mode": self.mode.value,
            }

        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "collection_name": collection_name,
                "scene": scene,
            }

    def create_from_preset(
        self,
        collection_name: str,
        scene: Union[PresetScene, str],
        embedding_model: str = "openai-3-small",
        overrides: Optional[Dict] = None,
        custom_fields: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        使用预定义场景创建 Collection

        Args:
            collection_name: Collection 名称
            scene: 预定义场景枚举或字符串 (PresetScene.RAG 或 "rag")
            embedding_model: Embedding 模型名称
            overrides: 覆盖默认配置
            custom_fields: 自定义字段列表

        Returns:
            包含创建结果和生成代码的字典
        """
        # 兼容枚举和字符串
        if isinstance(scene, PresetScene):
            scene_value = scene.value
        else:
            scene_value = scene

        return self.create_from_intent(
            collection_name=collection_name,
            scene=scene_value,
            embedding_model=embedding_model,
            custom_fields=custom_fields,
            overrides=overrides,
        )

    # ==================== Embedding 功能 ====================

    def init_embedding(
        self,
        api_key: str = None,
        provider: str = "openai",
        base_url: str = None,
    ) -> bool:
        """
        初始化 Embedding 服务

        Args:
            api_key: API 密钥
                - OpenAI: 可从环境变量 OPENAI_API_KEY 读取
                - HuggingFace: 暂不支持，请使用本地模型
            provider: Embedding 提供商 ("openai", "huggingface")
            base_url: 自定义 API 地址（用于兼容 OpenAI API 的服务）

        Returns:
            是否初始化成功
        """
        if provider == "openai":
            if not OPENAI_AVAILABLE:
                print("⚠️  OpenAI 库未安装。运行: pip install openai")
                return False

            api_key = api_key or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                print("⚠️  未找到 OpenAI API Key")
                print("   请设置环境变量 OPENAI_API_KEY 或传入 api_key 参数")
                return False

            self._embedding_api_key = api_key
            client_kwargs = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url

            self._openai_client = openai.OpenAI(**client_kwargs)
            return True

        elif provider == "huggingface":
            print("⚠️  HuggingFace Embedding 需要本地运行模型")
            print("   请使用 sentence_transformers 库自行生成向量")
            return False

        return False

    def embed_text(
        self,
        text: Union[str, List[str]],
        model: str = "openai-3-small",
    ) -> Union[List[float], List[List[float]]]:
        """
        生成文本的 Embedding 向量

        Args:
            text: 文本或文本列表
            model: Embedding 模型名称

        Returns:
            向量或向量列表
        """
        if not self._openai_client:
            # 尝试自动初始化
            if not self.init_embedding():
                raise RuntimeError(
                    "Embedding 服务未初始化。请先调用 init_embedding() "
                    "或设置 OPENAI_API_KEY 环境变量"
                )

        model_info = self.EMBEDDING_MODELS.get(model)
        if not model_info:
            raise ValueError(f"不支持的模型: {model}")

        if model_info["provider"] != "openai":
            raise RuntimeError(
                f"模型 {model} 需要本地运行，当前仅支持 OpenAI API"
            )

        # 调用 OpenAI API
        response = self._openai_client.embeddings.create(
            model=model_info["name"],
            input=text if isinstance(text, list) else [text],
        )

        # 提取向量
        if isinstance(text, list):
            return [item.embedding for item in response.data]
        else:
            return response.data[0].embedding

    def embed_and_insert(
        self,
        collection_name: str,
        texts: List[str],
        model: str = "openai-3-small",
        field_map: Dict[str, str] = None,
    ) -> Dict[str, Any]:
        """
        生成 Embedding 并插入数据

        Args:
            collection_name: Collection 名称
            texts: 文本列表
            model: Embedding 模型
            field_map: 字段映射，默认 {"text": "content"} 用于 text_search 场景

        Returns:
            插入结果
        """
        if not self._openai_client:
            if not self.init_embedding():
                return {"status": "error", "error": "Embedding 未初始化"}

        # 生成向量
        vectors = self.embed_text(texts, model=model)

        # 构建数据
        if field_map is None:
            field_map = {"text": "content"}

        data = []
        for i, text in enumerate(texts):
            row = {
                "id": i + 1,
                "vector": vectors[i],
                field_map.get("text", "text"): text,
            }
            data.append(row)

        # 插入
        try:
            result = self.client.insert(
                collection_name=collection_name,
                data=data
            )
            return {
                "status": "success",
                "insert_count": len(data),
                "result": result,
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
            }

    # ==================== 工具方法 ====================

    def list_presets(self) -> List[Dict[str, str]]:
        """列出所有可用的预定义场景"""
        return [
            {
                "scene": scene.value,
                "description": config["description"],
                "description_zh": config["description_zh"],
                "metric": config["metric_type"],
                "index": config["index_type"],
            }
            for scene, config in self.SCENE_CONFIGS.items()
        ]

    def list_embedding_models(self) -> List[Dict[str, Any]]:
        """列出所有支持的 Embedding 模型"""
        return [
            {
                "key": key,
                "dim": info["dim"],
                "name": info["name"],
                "provider": info["provider"],
            }
            for key, info in self.EMBEDDING_MODELS.items()
        ]

    def _get_scene_enum(self, scene: str) -> PresetScene:
        """将场景字符串转换为枚举"""
        scene_map = {
            "text_search": PresetScene.TEXT_SEARCH,
            "rag": PresetScene.RAG,
        }
        return scene_map.get(scene, PresetScene.TEXT_SEARCH)

    def _build_schema(
        self,
        config: Dict,
        dim: int,
        custom_fields: Optional[List[Dict]] = None
    ):
        """构建 Schema"""
        schema = self.client.create_schema(
            auto_id=False,
            enable_dynamic_field=config.get("enable_dynamic", True)
        )

        # 主键字段
        schema.add_field(
            field_name="id",
            datatype=DataType.INT64,
            is_primary=True,
            auto_id=False
        )

        # 向量字段
        schema.add_field(
            field_name="vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=dim
        )

        # 预定义标量字段
        for field in config.get("default_fields", []):
            if field not in ["id", "vector"]:
                schema.add_field(
                    field_name=field,
                    datatype=DataType.VARCHAR,
                    max_length=65535
                )

        # 自定义字段
        if custom_fields:
            for field_def in custom_fields:
                field_name = field_def.get("field_name")
                datatype = field_def.get("datatype")
                params = {k: v for k, v in field_def.items()
                         if k not in ["field_name", "datatype"]}

                if datatype == DataType.VARCHAR and "max_length" not in params:
                    params["max_length"] = 65535

                schema.add_field(
                    field_name=field_name,
                    datatype=datatype,
                    **params
                )

        return schema

    def _build_index_params(self, config: Dict):
        """构建索引参数"""
        index_params = self.client.prepare_index_params()

        index_params.add_index(
            field_name="id",
            index_type="AUTOINDEX",
            index_name="id_index"
        )

        index_params.add_index(
            field_name="vector",
            index_type=config.get("index_type", "AUTOINDEX"),
            metric_type=config.get("metric_type", "COSINE"),
            index_name="vector_index"
        )

        return index_params

    def _generate_code(
        self,
        collection_name: str,
        config: Dict,
        model_info: Dict,
        custom_fields: Optional[List[Dict]] = None
    ) -> str:
        """生成可执行的 Python 代码供用户审查"""

        code_lines = [
            '"""',
            f'自动生成的 Milvus Collection 创建代码',
            f'Collection: {collection_name}',
            f'场景: {config.get("description", "未指定")}',
            f'模型: {model_info["name"]} (维度: {model_info["dim"]})',
            f'Milvus模式: {self.mode.value}',
            '"""',
            '',
            'from pymilvus import MilvusClient, DataType',
            '',
            '# 连接 Milvus',
        ]

        code_lines.extend([
            f'# 本地 Milvus 服务器',
            f'client = MilvusClient(uri="{self.uri}"',
        ])
        if self.token:
            code_lines[-1] = code_lines[-1][:-1] + f', token="{self.token}")'
        else:
            code_lines[-1] = code_lines[-1] + ")"

        code_lines.extend([
            '',
            '# 创建 Schema',
            'schema = client.create_schema(',
            f'    auto_id=False,',
            f'    enable_dynamic_field={config.get("enable_dynamic", True)}',
            ')',
            '',
            '# 添加字段',
            'schema.add_field(',
            '    field_name="id",',
            '    datatype=DataType.INT64,',
            '    is_primary=True,',
            '    auto_id=False',
            ')',
            '',
            'schema.add_field(',
            f'    field_name="vector",',
            f'    datatype=DataType.FLOAT_VECTOR,',
            f'    dim={model_info["dim"]}',
            ')',
            '',
        ])

        for field in config.get("default_fields", []):
            if field not in ["id", "vector"]:
                code_lines.extend([
                    f'schema.add_field(',
                    f'    field_name="{field}",',
                    f'    datatype=DataType.VARCHAR,',
                    f'    max_length=65535',
                    f')',
                    '',
                ])

        if custom_fields:
            for field_def in custom_fields:
                field_name = field_def.get("field_name")
                datatype = field_def.get("datatype")
                params = {k: v for k, v in field_def.items()
                         if k not in ["field_name", "datatype"]}

                code_lines.append(f'# 自定义字段: {field_name}')
                code_lines.append(f'schema.add_field(')
                code_lines.append(f'    field_name="{field_name}",')
                code_lines.append(f'    datatype={datatype},')

                for key, value in params.items():
                    if isinstance(value, str):
                        code_lines.append(f'    {key}="{value}",')
                    elif isinstance(value, bool):
                        code_lines.append(f'    {key}={str(value)},')
                    else:
                        code_lines.append(f'    {key}={value},')

                code_lines[-1] = code_lines[-1][:-1] + ')'
                code_lines.append('')

        code_lines.extend([
            '# 准备索引参数',
            'index_params = client.prepare_index_params()',
            '',
            'index_params.add_index(',
            '    field_name="id",',
            '    index_type="AUTOINDEX",',
            '    index_name="id_index"',
            ')',
            '',
            'index_params.add_index(',
            '    field_name="vector",',
            f'    index_type="{config.get("index_type", "AUTOINDEX")}",',
            f'    metric_type="{config.get("metric_type", "COSINE")}",',
            '    index_name="vector_index"',
            ')',
            '',
            '# 创建 Collection',
            'client.create_collection(',
            f'    collection_name="{collection_name}",',
            '    schema=schema,',
            '    index_params=index_params,',
            f'    consistency_level="{config.get("consistency_level", "Bounded")}"',
            ')',
            '',
            'print(f"Collection {collection_name} 创建成功！")',
        ])

        return "\n".join(code_lines)


# 便捷函数
def quick_create(
    collection_name: str,
    scene: str,
    embedding_model: str = "openai-3-small",
    uri: str = None,
    token: str = None,
    **kwargs
) -> Dict[str, Any]:
    """
    快速创建 Collection 的便捷函数

    Args:
        collection_name: Collection 名称
        scene: 场景类型 (text_search, rag)
        embedding_model: Embedding 模型
        uri: Milvus 服务器地址 (默认 localhost:19530)
        token: 连接令牌
        **kwargs: 其他参数

    Returns:
        创建结果字典
    """
    builder = MilvusCollectionBuilder(uri=uri, token=token)
    return builder.create_from_intent(
        collection_name=collection_name,
        scene=scene,
        embedding_model=embedding_model,
        **kwargs
    )


if __name__ == "__main__":
    print("=" * 50)
    print("Milvus Collection Builder")
    print("=" * 50)

    print("\n支持的场景:")
    builder = MilvusCollectionBuilder()
    for preset in builder.list_presets():
        print(f"\n  {preset['scene']}: {preset['description_zh']}")

    print("\n支持的 Embedding 模型:")
    for model in builder.list_embedding_models():
        print(f"\n  {model['key']}")
        print(f"    维度: {model['dim']}")
        print(f"    名称: {model['name']}")
        print(f"    提供商: {model['provider']}")

    print("\n连接信息:")
    print(f"  默认地址: {builder.uri}")
    print("  需要 Milvus 服务器运行在 localhost:19530")
