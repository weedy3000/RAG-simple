"""
文档加载器模块
负责加载不同格式的文档文件
"""

import os
from typing import List


class DocumentLoader:
    """文档加载器类"""

    def __init__(self):
        """初始化文档加载器"""
        pass

    def load_document(self, file_path: str) -> str:
        """
        加载单个文档文件
        
        Args:
            file_path (str): 文档文件路径
            
        Returns:
            str: 文档内容
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文档文件未找到: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        return content

    def load_documents_from_directory(self, directory_path: str) -> List[str]:
        """
        从目录加载多个文档文件
        
        Args:
            directory_path (str): 文档目录路径
            
        Returns:
            List[str]: 文档内容列表
        """
        if not os.path.exists(directory_path):
            raise FileNotFoundError(f"文档目录未找到: {directory_path}")

        documents = []
        for filename in os.listdir(directory_path):
            file_path = os.path.join(directory_path, filename)
            # 只处理txt文件
            if os.path.isfile(file_path) and filename.endswith('.txt'):
                try:
                    content = self.load_document(file_path)
                    documents.append(content)
                except Exception as e:
                    print(f"加载文件 {filename} 时出错: {e}")
        
        return documents