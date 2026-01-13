"""
Intent Parser - 自然语言意图解析器

将用户的自然语言输入转换为 Milvus Collection 创建所需的参数。

注意：这是一个基于关键词匹配的简单解析器，不是完整的 NLU 系统。
对于复杂需求，请直接使用 MilvusCollectionBuilder 的 API。
"""

import re
from typing import Dict, List, Optional, Tuple
from enum import Enum


class PresetScene(Enum):
    """预定义场景枚举（与 milvus_builder 保持一致）"""
    TEXT_SEARCH = "text_search"
    RAG = "rag"


class IntentParser:
    """
    自然语言意图解析器

    将用户的自然语言描述转换为结构化的 Milvus Collection 配置参数。
    """

    # 场景关键词映射
    SCENE_KEYWORDS = {
        PresetScene.TEXT_SEARCH: [
            "文本", "文档", "语义", "搜索", "检索",
            "text", "document", "semantic", "search", "retrieval",
            "faq", "问答",
        ],
        PresetScene.RAG: [
            "rag", "RAG", "知识库", "知识",
            "knowledge", "kb", "base",
            "增强", "retrieval augmented",
        ],
    }

    # Embedding 模型关键词映射
    EMBEDDING_KEYWORDS = {
        "openai-3-large": ["text-embedding-3-large", "3-large", "3072", "3 large"],
        "openai-3-small": ["text-embedding-3-small", "3-small", "1536", "3 small"],
        "openai-ada-002": ["ada-002", "ada 002", "ada"],
        "bge-m3": ["bge-m3", "bge m3", "bge m3"],
        "bge-large": ["bge-large", "bge large"],
        "e5-large": ["e5", "e5-large", "e5 large"],
        "sentence-transformer": ["sentence", "transformer", "mpnet", "768"],
    }

    # 相似度类型关键词
    METRIC_KEYWORDS = {
        "COSINE": ["余弦", "角度", "cosine", "cos", "语义"],
        "L2": ["欧氏", "l2", "euclidean", "精确"],
        "IP": ["内积", "点积", "ip", "dot", "inner product"],
    }

    # 索引类型关键词
    INDEX_KEYWORDS = {
        "AUTOINDEX": ["auto", "自动", "default"],
        "HNSW": ["hnsw", "hns", "h-n-s-w"],
        "IVF": ["ivf", "i-v-f"],
        "FLAT": ["flat", "暴力", "brute"],
    }

    # 高级功能关键词（超出支持范围）
    ADVANCED_KEYWORDS = {
        "多向量": ["多向量", "multi vector", "multi-vector", "multiple vectors"],
        "分区键": ["分区", "partition", "partition key"],
        "嵌套字段": ["嵌套", "nested", "array"],
    }

    def __init__(self, confidence_threshold: float = 0.3):
        """
        初始化解析器

        Args:
            confidence_threshold: 置信度阈值，低于此值会发出警告
        """
        self.confidence_threshold = confidence_threshold

    def parse(self, user_input: str) -> Dict:
        """
        解析用户输入，返回意图配置

        Args:
            user_input: 用户的自然语言输入

        Returns:
            包含解析结果的字典：
            {
                "scene": "场景名称",
                "embedding_model": "模型名称",
                "overrides": {配置覆盖},
                "confidence": 置信度,
                "warnings": [警告列表],
                "debug": {调试信息}
            }
        """
        result = {
            "scene": PresetScene.TEXT_SEARCH.value,
            "embedding_model": "openai-3-small",
            "overrides": {},
            "confidence": 0.0,
            "warnings": [],
            "debug": {},
        }

        # 转小写用于匹配
        input_lower = user_input.lower()

        # 1. 场景识别
        scene_result = self._match_scene(input_lower)
        result["scene"] = scene_result["scene"]
        result["confidence"] = max(result["confidence"], scene_result["confidence"])
        result["debug"]["scene_match"] = scene_result

        if scene_result["confidence"] < self.confidence_threshold:
            result["warnings"].append(
                f"无法确定场景（置信度: {scene_result['confidence']:.0%}）。"
                f"将使用默认场景: {result['scene']}。"
            )

        # 2. Embedding 模型识别
        model_result = self._match_embedding_model(input_lower)
        result["embedding_model"] = model_result["model"]
        result["confidence"] = max(result["confidence"], model_result["confidence"])
        result["debug"]["model_match"] = model_result

        # 3. 相似度类型识别
        metric_result = self._match_metric_type(input_lower)
        if metric_result["metric"]:
            result["overrides"]["metric_type"] = metric_result["metric"]
        result["debug"]["metric_match"] = metric_result

        # 4. 索引类型识别
        index_result = self._match_index_type(input_lower)
        if index_result["index"]:
            result["overrides"]["index_type"] = index_result["index"]
        result["debug"]["index_match"] = index_result

        # 5. 检测高级功能（不支持）
        advanced_features = self._detect_advanced_features(input_lower)
        if advanced_features:
            result["warnings"].append(
                f"检测到高级功能需求: {', '.join(advanced_features)}。"
                "这些功能超出了本工具的支持范围，"
                "建议使用生成的代码作为起点进行手动配置。"
            )

        # 6. 提取自定义字段
        custom_fields = self._extract_custom_fields(user_input)
        if custom_fields:
            result["custom_fields"] = custom_fields
            result["debug"]["custom_fields"] = custom_fields

        # 7. 整体置信度评估
        if result["warnings"]:
            result["confidence"] *= 0.8  # 有警告时降低置信度

        return result

    def _match_scene(self, input_lower: str) -> Dict:
        """匹配场景"""
        best_match = {
            "scene": PresetScene.TEXT_SEARCH.value,
            "confidence": 0.0,
            "matches": [],
        }

        for scene, keywords in self.SCENE_KEYWORDS.items():
            matches = [kw for kw in keywords if kw.lower() in input_lower]
            if matches:
                # 简单的置信度计算：匹配关键词数量 / 总关键词数量
                confidence = min(len(matches) / 3, 1.0)  # 最多3个关键词就能达到100%

                if confidence > best_match["confidence"]:
                    best_match = {
                        "scene": scene.value,
                        "confidence": confidence,
                        "matches": matches,
                    }

        return best_match

    def _match_embedding_model(self, input_lower: str) -> Dict:
        """匹配 Embedding 模型"""
        for model, keywords in self.EMBEDDING_KEYWORDS.items():
            for kw in keywords:
                if kw.lower() in input_lower:
                    return {
                        "model": model,
                        "confidence": 0.9,
                        "matched_keyword": kw,
                    }

        # 默认返回
        return {
            "model": "openai-3-small",
            "confidence": 0.5,
            "matched_keyword": None,
        }

    def _match_metric_type(self, input_lower: str) -> Dict:
        """匹配相似度类型"""
        for metric, keywords in self.METRIC_KEYWORDS.items():
            for kw in keywords:
                if kw.lower() in input_lower:
                    return {
                        "metric": metric,
                        "confidence": 0.8,
                        "matched_keyword": kw,
                    }

        return {"metric": None, "confidence": 0.0, "matched_keyword": None}

    def _match_index_type(self, input_lower: str) -> Dict:
        """匹配索引类型"""
        for index, keywords in self.INDEX_KEYWORDS.items():
            for kw in keywords:
                if kw.lower() in input_lower:
                    return {
                        "index": index,
                        "confidence": 0.7,
                        "matched_keyword": kw,
                    }

        return {"index": None, "confidence": 0.0, "matched_keyword": None}

    def _detect_advanced_features(self, input_lower: str) -> List[str]:
        """检测不支持的高级功能"""
        detected = []

        for feature, keywords in self.ADVANCED_KEYWORDS.items():
            if any(kw.lower() in input_lower for kw in keywords):
                detected.append(feature)

        return detected

    def _extract_custom_fields(self, user_input: str) -> List[Dict]:
        """
        从用户输入中提取自定义字段

        支持的模式：
        - "包含xxx字段"
        - "fields: xxx, yyy"
        - "添加field: xxx"
        """
        from pymilvus import DataType

        fields = []

        # 模式1: "包含xxx字段"
        pattern1 = r'包含\s*["\']?([a-zA-Z_]\w*)["\']?\s*字段'
        matches = re.findall(pattern1, user_input)
        for field_name in matches:
            fields.append({
                "field_name": field_name,
                "datatype": DataType.VARCHAR,
                "max_length": 65535
            })

        # 模式2: "fields: xxx, yyy" 或 "field: xxx"
        pattern2 = r'fields?\s*[:：]\s*([a-zA-Z_]\w*(?:\s*,\s*[a-zA-Z_]\w*)*)'
        match = re.search(pattern2, user_input)
        if match:
            field_names = [f.strip() for f in match.group(1).split(',')]
            for field_name in field_names:
                fields.append({
                    "field_name": field_name,
                    "datatype": DataType.VARCHAR,
                    "max_length": 65535
                })

        return fields

    def suggest_scene(self, user_input: str) -> List[Dict]:
        """
        根据用户输入建议可能的场景

        Args:
            user_input: 用户输入

        Returns:
            按置信度排序的场景建议列表
        """
        input_lower = user_input.lower()
        suggestions = []

        for scene, keywords in self.SCENE_KEYWORDS.items():
            matches = [kw for kw in keywords if kw.lower() in input_lower]
            if matches:
                confidence = min(len(matches) / 3, 1.0)
                suggestions.append({
                    "scene": scene.value,
                    "confidence": confidence,
                    "matched_keywords": matches,
                })

        # 按置信度排序
        suggestions.sort(key=lambda x: x["confidence"], reverse=True)

        return suggestions

    @staticmethod
    def format_parse_result(result: Dict) -> str:
        """
        格式化解析结果为可读字符串

        Args:
            result: parse() 返回的结果字典

        Returns:
            格式化的字符串
        """
        lines = [
            "=" * 50,
            "意图解析结果",
            "=" * 50,
            f"场景: {result['scene']}",
            f"Embedding模型: {result['embedding_model']}",
            f"置信度: {result['confidence']:.0%}",
        ]

        if result.get("overrides"):
            lines.append("\n配置覆盖:")
            for key, value in result["overrides"].items():
                lines.append(f"  {key}: {value}")

        if result.get("custom_fields"):
            lines.append("\n自定义字段:")
            for field in result["custom_fields"]:
                lines.append(f"  - {field['field_name']}")

        if result.get("warnings"):
            lines.append("\n⚠️  警告:")
            for warning in result["warnings"]:
                lines.append(f"  {warning}")

        lines.append("=" * 50)

        return "\n".join(lines)


# 便捷函数
def parse_intent(user_input: str, threshold: float = 0.3) -> Dict:
    """
    便捷函数：解析自然语言意图

    Args:
        user_input: 用户的自然语言输入
        threshold: 置信度阈值

    Returns:
        解析结果字典
    """
    parser = IntentParser(confidence_threshold=threshold)
    return parser.parse(user_input)


if __name__ == "__main__":
    # 示例：测试意图解析
    parser = IntentParser()

    test_inputs = [
        "我要做一个文档搜索系统",
        "建一个RAG知识库，用BGE模型",
        "用OpenAI建一个文本搜索库",
        "我要建一个包含title和author字段的文档库",
    ]

    print("=" * 60)
    print("Intent Parser 测试")
    print("=" * 60)

    for test_input in test_inputs:
        print(f"\n输入: {test_input}")
        result = parser.parse(test_input)
        print(IntentParser.format_parse_result(result))
