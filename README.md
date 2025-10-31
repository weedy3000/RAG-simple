# RAG系统 (Retrieval-Augmented Generation)

这是一个基于Python的完整RAG系统，包含以下功能：

1. 文档加载和文本分割
2. 向量嵌入和存储
3. 信息检索
4. 问答系统

> 注意：为了减少依赖冲突问题，本系统使用了简化的嵌入模型实现，不依赖于大型预训练模型。在生产环境中，您可以替换为更强大的嵌入模型。

## 项目结构

```
rag/
├── README.md
├── requirements.txt
├── data/
│   └── sample.txt
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── text_splitter.py
│   ├── embedding.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── qa_system.py
│   └── cli.py
└── main.py
```

## 安装依赖

```bash
pip install -r requirements.txt
```

如果遇到依赖冲突问题，可以尝试以下解决方案：

1. 升级pip到最新版本：
```bash
pip install --upgrade pip
```

2. 如果仍然遇到问题，可以逐个安装依赖：
```bash
pip install langchain==0.1.0
pip install sentence-transformers==2.2.2
pip install faiss-cpu==1.7.4
pip install torch==1.12.0
pip install "transformers>=4.33.0,<4.35.0"
pip install tqdm==4.66.1
pip install "numpy>=1.21.0,<1.25.0"
```

## 使用方法

### 1. 准备数据
将您的文档文件（.txt格式）放入`data/`目录中。系统会自动处理该目录下的所有.txt文件。

### 2. 运行系统
```bash
# 处理data目录下的所有文档并启动问答系统
python main.py --data-path data/

# 或者处理单个文档文件
python main.py --data-path data/sample.txt
```

### 3. 交互式问答
系统启动后，您会看到类似以下的提示：
```
=== RAG问答系统 ===
输入您的问题，或输入 'quit' 退出

问题: 
```

输入您的问题，系统会根据之前加载的文档内容生成答案。

### 4. 退出系统
输入 'quit'、'exit' 或 '退出' 可以退出系统。

## 系统组件说明

- **document_loader.py**: 负责加载文档文件
- **text_splitter.py**: 将长文档分割成小块以便处理
- **embedding.py**: 使用预训练模型将文本转换为向量
- **vector_store.py**: 存储和检索文本向量
- **retriever.py**: 根据查询检索相关文档片段
- **qa_system.py**: 核心问答系统，结合检索和生成
- **cli.py**: 命令行界面，提供用户交互功能

## 自定义配置

您可以在以下位置调整系统配置：
- `src/text_splitter.py`: 修改文本分割的块大小和重叠大小
- `src/embedding.py`: 更换不同的嵌入模型
- `src/qa_system.py`: 调整生成参数