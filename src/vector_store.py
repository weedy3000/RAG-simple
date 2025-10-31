"""
向量存储模块
负责存储和检索文本嵌入向量
"""

import numpy as np
import faiss
from typing import List, Tuple


class VectorStore:
    """向量存储类"""

    def __init__(self, dimension: int):
        """
        初始化向量存储
        
        Args:
            dimension (int): 向量的维度
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)  # 使用L2距离的平面索引
        self.texts = []  # 存储对应的文本

    def add_texts(self, texts: List[str], embeddings: np.ndarray):
        """
        添加文本和对应的嵌入向量到存储中
        
        Args:
            texts (List[str]): 文本列表
            embeddings (np.ndarray): 对应的嵌入向量
        """
        # 添加向量到FAISS索引
        self.index.add(embeddings)
        
        # 保存对应的文本
        self.texts.extend(texts)

    def search(self, query_embedding: np.ndarray, k: int = 5,distance_threshold=0.8) -> List[Tuple[float, str]]:
        """
        根据查询向量搜索最相似的文本
        
        Args:
            query_embedding (np.ndarray): 查询向量
            k (int): 返回最相似的k个结果
            
        Returns:
            List[Tuple[float, str]]: 相似度得分和文本的元组列表，按相似度降序排列
        """
        # 执行搜索
        distances, indices = self.index.search(query_embedding.reshape(1, -1), k)
        # print(distances)
        # print(indices)
        # print(self.texts)
        # 整理结果
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            # 确保索引有效
            if 0 <= idx < len(self.texts):
                distance = float(distances[0][i])
                # 应用阈值过滤（如果设置了阈值）
                if distance_threshold is None or distance < distance_threshold:
                    text = self.texts[idx]
                    results.append((distance, text))
        
        # 按距离升序排列（距离越小越相似）
        results.sort(key=lambda x: x[0])
        
        return results

    def get_storage_info(self) -> dict:
        """
        获取存储信息
        
        Returns:
            dict: 包含存储信息的字典
        """
        return {
            "dimension": self.dimension,
            "num_vectors": self.index.ntotal,
            "num_texts": len(self.texts)
        }