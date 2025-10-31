"""
文本分割器模块
负责将长文档分割成较小的块以便处理
"""

from typing import List


class TextSplitter:
    """文本分割器类"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        初始化文本分割器
        
        Args:
            chunk_size (int): 每个文本块的最大长度
            chunk_overlap (int): 相邻文本块之间的重叠长度
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        """
        将文本分割成较小的块
        
        Args:
            text (str): 要分割的文本
            
        Returns:
            List[str]: 分割后的文本块列表
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # 计算当前块的结束位置
            end = start + self.chunk_size
            
            # 如果不是最后一块，尝试在句号后分割以保持语义完整性
            if end < text_length:
                # 在chunk_size附近寻找句号、感叹号或问号作为分割点
                split_pos = end
                for i in range(end, start, -1):
                    if text[i] in '.!?。！？':
                        split_pos = i + 1
                        break
                end = min(split_pos, text_length)
            
            # 提取文本块
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # 更新下一个块的起始位置
            start = end - self.chunk_overlap
            if start >= text_length:
                break
                
        return chunks

    def split_documents(self, documents: List[str]) -> List[str]:
        """
        将多个文档分割成文本块
        
        Args:
            documents (List[str]): 文档列表
            
        Returns:
            List[str]: 所有文档分割后的文本块列表
        """
        all_chunks = []
        for doc in documents:
            chunks = self.split_text(doc)
            all_chunks.extend(chunks)
        
        return all_chunks