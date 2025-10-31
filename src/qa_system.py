"""
问答系统模块
实现RAG的核心功能
"""

from typing import List, Tuple
from src.retriever import Retriever
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
import sys
model_path = r"/root/autodl-fs/model/qwen2.5_3b"
import os
class QASystem:
    """问答系统类"""

    def __init__(self, retriever: Retriever,model_path:str,threshold:float):
        """
        初始化问答系统
        
        Args:
            retriever (Retriever): 检索器实例
        """
        self.retriever = retriever
        self.qa_pipeline = None
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.threshold=threshold
        self._initialize_qa_model()
    def _initialize_qa_model(self):
        """初始化问答模型"""
        try:
            # 使用较小的模型以减少资源消耗
            
            #model_name = model_path  # 可以替换为更适合的中文模型
            tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            model = AutoModelForCausalLM.from_pretrained(self.model_path)
            
            # 添加pad token
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            self.qa_pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
        except Exception as e:
            print(f"初始化问答模型时出错: {e}")
            # 如果无法加载高级模型，则使用简单的基于模板的生成方法
            self.qa_pipeline = None

    def answer_question(self, question: str, top_k: int = 3) -> str:
        """
        回答问题
        
        Args:
            question (str): 用户的问题
            top_k (int): 检索的上下文片段数量
            
        Returns:
            str: 生成的答案
        """
        # 检索相关文档
        retrieved_docs = self.retriever.retrieve(question, top_k,self.threshold)
        
        # 构建上下文
        context = "\n".join([doc for _, doc in retrieved_docs])
        #print('context:',context)
        # 生成答案
        if self.qa_pipeline:
            # 使用模型生成答案
            prompt = f"你需要回答问题，你可能会获得一段上下文信息，如果提供了上下文信息，那么你必须参考上下文的信息来修正你的回答，如果没有上下文，那么你直接回答问题，但是要注明答案的局限性。\n\n上下文：{context}\n\n问题：{question}\n\n答案："
            
            # 限制输入长度以避免内存问题
            inputs = self.qa_pipeline.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            
            with torch.no_grad():
                outputs = self.qa_pipeline.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.qa_pipeline.tokenizer.eos_token_id
                )
                
            answer = self.qa_pipeline.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 移除提示部分，只保留生成的答案
            answer = answer[len(prompt):].strip()
        else:
            # 简单的基于模板的回答方式
            if context:
                answer = f"根据检索到的信息，{context[:200]}..."  # 截取前200个字符
            else:
                answer = "抱歉，我没有找到相关信息来回答您的问题。"
        
        return answer

    def add_documents(self, documents: List[str]):
        """
        将文档添加到问答系统中
        
        Args:
            documents (List[str]): 要添加的文档列表
        """
        self.retriever.add_documents(documents)