"""
向量嵌入模块
负责将文本转换为向量表示
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union


class EmbeddingModel:
    """向量嵌入模型类"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        初始化嵌入模型
        
        Args:
            model_name (str): 要使用的预训练模型名称
        """
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """加载预训练的嵌入模型"""
        try:
            self.model = SentenceTransformer(self.model_name)
        except Exception as e:
            print(f"加载嵌入模型时出错: {e}")
            raise

    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        将文本编码为向量
        
        Args:
            texts (Union[str, List[str]]): 单个文本或文本列表
            
        Returns:
            np.ndarray: 文本的向量表示
        """
        if self.model is None:
            raise RuntimeError("嵌入模型未正确加载")
        
        # 确保输入是列表格式
        if isinstance(texts, str):
            texts = [texts]
        
        # 编码文本
        embeddings = self.model.encode(texts)
        
        # 如果只有一个文本，返回一维数组；否则返回二维数组
        if len(embeddings) == 1:
            return embeddings[0]
        else:
            return np.array(embeddings)

    def get_embedding_dimension(self) -> int:
        """
        获取嵌入向量的维度
        
        Returns:
            int: 嵌入向量的维度
        """
        # 编码一个示例文本以获取维度
        sample_embedding = self.encode("示例文本")
        return len(sample_embedding)