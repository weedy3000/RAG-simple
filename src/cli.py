"""
命令行界面模块
提供用户与RAG系统交互的接口
"""

import argparse
import os
from typing import List
from src.document_loader import DocumentLoader
from src.text_splitter import TextSplitter
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.qa_system import QASystem


class RAGCLI:
    """RAG命令行界面类"""

    def __init__(self,args):
        """初始化RAG CLI"""
        self.document_loader = DocumentLoader()
        self.text_splitter = TextSplitter(chunk_size=500, chunk_overlap=50)
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore(dimension=self.embedding_model.get_embedding_dimension())
        self.retriever = Retriever(self.embedding_model, self.vector_store)
        self.qa_system = QASystem(self.retriever, model_path=args.model_path,threshold=args.threshold)

    def load_and_process_documents(self, data_path: str):
        """
        加载和处理文档
        
        Args:
            data_path (str): 数据文件或目录路径
        """
        print(f"正在加载文档: {data_path}")
        
        # 判断是文件还是目录
        if os.path.isfile(data_path):
            documents = [self.document_loader.load_document(data_path)]
        elif os.path.isdir(data_path):
            documents = self.document_loader.load_documents_from_directory(data_path)
        else:
            raise ValueError(f"无效的路径: {data_path}")
        
        if not documents:
            print("未找到任何文档")
            return
        
        print(f"已加载 {len(documents)} 个文档")
        
        # 分割文档
        print("正在分割文档...")
        texts = self.text_splitter.split_documents(documents)
        print(f"文档已分割为 {len(texts)} 个文本块")
        
        # 添加到问答系统
        print("正在处理文本嵌入...")
        self.qa_system.add_documents(texts)
        print("文档处理完成!")

    def interactive_qa(self):
        """启动交互式问答模式"""
        print("=== RAG问答系统 ===")
        print("输入您的问题，或输入 'quit' 退出")
        
        while True:
            try:
                question = input("\n问题: ").strip()
                
                if question.lower() in ['quit', 'exit', '退出']:
                    print("再见!")
                    break
                    
                if not question:
                    continue
                    
                print("正在生成答案...")
                answer = self.qa_system.answer_question(question)
                print(f"答案: {answer}")
                
            except KeyboardInterrupt:
                print("\n\n再见!")
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")
                raise e
                

    def run(self, args):
        """
        运行CLI
        
        Args:
            args: 命令行参数
        """
        # 如果提供了数据路径，则加载和处理文档
        if args.data_path:
            try:
                self.load_and_process_documents(args.data_path)
            except Exception as e:
                print(f"加载文档时出错: {e}")
                return
        
        # 启动交互式问答模式
        self.interactive_qa()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="RAG问答系统")
    parser.add_argument("--data-path", type=str, default='data/sample.txt',help="文档文件或目录路径")
    parser.add_argument("--model-path", type=str, default='Qwen2.5-3B-Instruct',help="模型路径")
    parser.add_argument("--threshold", type=int, default=1.5,help="阈值")
    args = parser.parse_args()
    
    cli = RAGCLI(args)
    cli.run(args)


if __name__ == "__main__":
    main()