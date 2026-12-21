"""支持 `python -m cli <子命令>` 运行（cli/__main__.py）。"""
from cli.main import main  # 主入口

if __name__ == "__main__":  # 直接以模块方式运行时
    raise SystemExit(main())  # 用 main 的返回值作为进程退出码
