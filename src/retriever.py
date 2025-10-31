"""
检索器模块
负责根据查询检索相关的文档片段
"""

from typing import List, Tuple
import numpy as np
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore


class Retriever:
    """检索器类"""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore):
        """
        初始化检索器
        
        Args:
            embedding_model (EmbeddingModel): 嵌入模型实例
            vector_store (VectorStore): 向量存储实例
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(self, query: str, k: int = 5,threshold=0.8) -> List[Tuple[float, str]]:
        """
        根据查询检索最相关的文档片段
        
        Args:
            query (str): 查询文本
            k (int): 返回最相关的k个结果
            
        Returns:
            List[Tuple[float, str]]: 相似度得分和文本的元组列表，按相似度降序排列
        """
        # 将查询转换为向量
        query_embedding = self.embedding_model.encode(query)
        
        # 在向量存储中搜索
        results = self.vector_store.search(query_embedding, k,threshold)
        
        return results

    def add_documents(self, texts: List[str]):
        """
        将文档添加到检索器中
        
        Args:
            texts (List[str]): 要添加的文档文本列表
        """
        if not texts:
            return
            
        # 为所有文本生成嵌入
        embeddings = self.embedding_model.encode(texts)
        
        # 添加到向量存储
        self.vector_store.add_texts(texts, embeddings)