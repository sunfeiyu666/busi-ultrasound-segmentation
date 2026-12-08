import importlib
import subprocess
import sys
from pathlib import Path

errors = []

print(f"Python: {sys.version.split()[0]}")
print(f"解释器: {sys.executable}")

# if Path(sys.prefix).name.lower() != "busi-cv":
#     errors.append("当前解释器不属于 busi-cv，请切换环境后重试。")

modules = {}
for package, module in {
    "PyTorch": "torch",
    "NumPy": "numpy",
    "Pillow": "PIL",
    "OpenCV": "cv2",
    "Gradio": "gradio",
}.items():
    try:
        modules[module] = importlib.import_module(module)
        print(f"[通过] {package} {modules[module].__version__}")
    except Exception as exc:
        errors.append(f"{package} 导入失败：{exc}")

result = subprocess.run([sys.executable, "-m", "pip", "check"])
if result.returncode != 0:
    errors.append("pip check 未通过，请查看上方的依赖错误。")

torch = modules.get("torch")
if torch is not None:
    if torch.version.cuda is None:
        errors.append("当前安装的是 CPU 版 PyTorch。")
    elif not torch.cuda.is_available():
        errors.append(f"PyTorch 带 CUDA {torch.version.cuda}，但 GPU 不可用。")
    else:
        try:
            value = (torch.ones(2, device="cuda:0") + 1).sum().item()
            print(f"[通过] CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)}")
            print(f"[通过] GPU 张量计算，结果为 {value}")
        except Exception as exc:
            errors.append(f"GPU 张量计算失败：{exc}")

if errors:
    print("\n环境检查未通过")
    for error in errors:
        print(f"[失败] {error}")
    raise SystemExit(1)

print("\n环境检查通过，可以运行本项目的 GPU 训练。")