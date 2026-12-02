"""
启动网页服务并自动打开浏览器。运行：python run.py
"""
import threading
import webbrowser

import uvicorn

from app.config import settings
from app.main import app

HOST, PORT = "127.0.0.1", 8000


def main():
    if not settings.has_key:
        print("提示：还没有配置 API key，网页能打开但问答会报错。请编辑仓库根目录的 .env")
    threading.Timer(1.2, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    print(f"服务已启动：http://{HOST}:{PORT}   （关闭这个窗口或按 Ctrl+C 停止）")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
