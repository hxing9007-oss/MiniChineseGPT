"""MiniChineseGPT 原生桌面入口：在 PyCharm 中直接运行本文件。"""
import os
import subprocess
import sys
from pathlib import Path


def launch(manager=None, run=True):
    """创建真正的 Tk 桌面窗口，不启动 HTTP 服务或打开浏览器。"""
    from gui_desktop import DesktopApp
    app = DesktopApp(manager=manager)
    if run:
        app.mainloop()
    return app


def main():
    """优先使用项目已有虚拟环境；从其他解释器运行时自动转交。"""
    project = Path(__file__).resolve().parent
    virtual = project / '.venv'
    python = virtual / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if Path(sys.prefix).resolve() != virtual.resolve():
        if not python.is_file():
            raise RuntimeError('找不到项目 .venv，请在 PyCharm 中选择项目的虚拟环境解释器')
        return subprocess.call([str(python), '-X', 'utf8', str(Path(__file__).resolve())], cwd=project)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'
    window = launch()
    del window
    import gc
    gc.collect()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
