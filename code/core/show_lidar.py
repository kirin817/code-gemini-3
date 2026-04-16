import subprocess
import os
import sys

EXE_PATH = r"D:\Livox-SDK\Livox-SDK-master\build\sample_cc\lidar\Release\lidar_sample_cc.exe"
WORK_DIR = os.path.dirname(EXE_PATH)

print("⏳ 启动雷达数据采集...")

# subprocess.run 会阻塞运行，直到 C++ 端执行了 exit(0) 自动退出
result = subprocess.run([EXE_PATH], cwd=WORK_DIR)

# 检查 C++ 程序的退出状态码
if result.returncode == 0:
    print("🎯 采集结束，文件已自动保存，程序安全退出。")
    sys.exit(0)
else:
    print(f"❌ 采集异常中断，C++ 程序退出码: {result.returncode}")
    sys.exit(1)