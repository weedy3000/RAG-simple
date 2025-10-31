"""
RAG系统主程序入口
整合所有组件并提供完整的RAG功能
"""

import os
import sys
from src.cli import main as cli_main


def setup_environment():
    """设置环境变量"""
    # 将src目录添加到Python路径中
    src_path = os.path.join(os.path.dirname(__file__), 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def main():
    """主函数"""
    # 设置环境
    setup_environment()
    
    # 运行CLI
    cli_main()


if __name__ == "__main__":
    main()