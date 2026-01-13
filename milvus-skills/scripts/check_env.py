#!/usr/bin/env python3
"""
Milvus 环境检测脚本

检查当前 Python 环境是否满足 milvus-skills 的要求。
如果不满足，提供修复建议或自动修复。
"""

import sys
import subprocess
from pathlib import Path


class Colors:
    """终端颜色"""
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    END = '\033[0m'


def print_header(text):
    print(f"\n{Colors.BLUE}{'=' * 60}{Colors.END}")
    print(f"{Colors.BLUE}{text}{Colors.END}")
    print(f"{Colors.BLUE}{'=' * 60}{Colors.END}\n")


def print_ok(text):
    print(f"{Colors.GREEN}✅ {text}{Colors.END}")


def print_warn(text):
    print(f"{Colors.YELLOW}⚠️  {text}{Colors.END}")


def print_error(text):
    print(f"{Colors.RED}❌ {text}{Colors.END}")


def print_info(text):
    print(f"{Colors.BLUE}ℹ️  {text}{Colors.END}")


def get_python_info():
    """获取 Python 信息"""
    print_header("Python 环境")
    print_info(f"Python 版本: {sys.version}")
    print_info(f"Python 路径: {sys.executable}")
    print_info(f"平台: {sys.platform}")

    # 检查版本
    if sys.version_info >= (3, 9):
        print_ok(f"Python 版本符合要求 (>= 3.9)")
        return True
    else:
        print_error(f"Python 版本过低，需要 3.9+，当前 {sys.version_info.major}.{sys.version_info.minor}")
        return False


def check_package_installed(package_name):
    """检查包是否已安装"""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", package_name],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if line.startswith('Version:'):
                    return line.split(':')[1].strip()
        return None
    except Exception:
        return None


def check_milvus_packages():
    """检查 Milvus 相关包"""
    print_header("Milvus 包检查")

    pymilvus_version = check_package_installed("pymilvus")
    openai_version = check_package_installed("openai")

    issues = []

    # 检查 pymilvus
    if pymilvus_version:
        print_ok(f"pymilvus 已安装: {pymilvus_version}")

        # 检查版本
        major, minor, patch = map(int, pymilvus_version.split('.')[:3])
        if major < 2 or (major == 2 and minor < 6):
            print_warn(f"pymilvus 版本较低，建议升级到 2.6.x")
            issues.append("pymilvus 版本过低")
    else:
        print_error("pymilvus 未安装")
        issues.append("缺少 pymilvus")

    # 检查 openai
    if openai_version:
        print_ok(f"openai 已安装: {openai_version}")
    else:
        print_warn("openai 未安装 (Embedding 功能需要)")
        issues.append("缺少 openai")

    return len(issues) == 0, issues


def check_openai_key():
    """检查 OpenAI API Key"""
    print_header("OpenAI API Key")

    import os
    api_key = os.environ.get('OPENAI_API_KEY')

    if api_key:
        # 只显示前几位
        masked = api_key[:8] + "..." if len(api_key) > 8 else "***"
        print_ok(f"OPENAI_API_KEY 已设置: {masked}")
        return True
    else:
        print_warn("OPENAI_API_KEY 未设置 (Embedding 功能需要)")
        print_info("设置方法: export OPENAI_API_KEY='your-key-here'")
        return False


def check_milvus_server():
    """检查 Milvus 服务器"""
    print_header("Milvus 服务器")

    try:
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex(('localhost', 19530))
        sock.close()

        if result == 0:
            print_ok("Milvus 服务器正在运行 (localhost:19530)")
            return True
        else:
            print_warn("Milvus 服务器未运行 (localhost:19530)")
            print_info("使用以下命令启动:")
            print_info("  docker run -d -p 19530:19530 milvusdb/milvus:latest")
            return False
    except Exception as e:
        print_warn(f"无法检查 Milvus 服务器: {e}")
        return False


def check_skill_files():
    """检查技能文件"""
    print_header("技能文件")

    skill_dir = Path.home() / ".claude" / "skills" / "milvus-skills"

    if skill_dir.exists():
        print_ok(f"技能目录存在: {skill_dir}")

        required_files = [
            "SKILL.md",
            "milvus_builder.py",
            "intent_parser.py",
            "requirements.txt"
        ]

        missing = []
        for f in required_files:
            if (skill_dir / f).exists():
                print_ok(f"  {f}")
            else:
                print_error(f"  {f} 缺失")
                missing.append(f)

        return len(missing) == 0
    else:
        print_error(f"技能目录不存在: {skill_dir}")
        return False


def print_fix_command(issues):
    """打印修复命令"""
    if not issues:
        return

    print_header("修复建议")

    has_pymilvus_issue = any("pymilvus" in issue for issue in issues)
    has_openai_issue = any("openai" in issue for issue in issues)

    if has_pymilvus_issue:
        print_info("安装/升级 pymilvus:")
        print(f"{Colors.YELLOW}pip install -U pymilvus{Colors.END}")
        print()

    if has_openai_issue:
        print_info("安装 openai:")
        print(f"{Colors.YELLOW}pip install openai{Colors.END}")
        print()


def main():
    """主函数"""
    print_header("Milvus Skills 环境检测")

    all_ok = True

    # 检查 Python
    if not get_python_info():
        all_ok = False

    # 检查包
    packages_ok, issues = check_milvus_packages()
    if not packages_ok:
        all_ok = False

    # 检查 API Key
    check_openai_key()

    # 检查服务器
    check_milvus_server()

    # 检查技能文件
    if not check_skill_files():
        all_ok = False

    # 打印修复建议
    if issues:
        print_fix_command(issues)

    # 总结
    print_header("检测总结")

    if all_ok:
        print_ok("环境检查通过！可以正常使用 milvus-skills")
        print()
        print_info("开始使用:")
        print_info("  builder = MilvusCollectionBuilder()")
        print_info("  result = builder.create_from_preset('my_collection', scene='rag')")
        return 0
    else:
        print_error("环境存在问题，请根据上述建议修复后重试")
        return 1


if __name__ == "__main__":
    sys.exit(main())
