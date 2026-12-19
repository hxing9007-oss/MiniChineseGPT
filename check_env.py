"""直接运行：创建/使用项目 .venv，诊断 CUDA，并按需安装官方 PyTorch。"""
import csv
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import venv

import config as C


def run_command(args, timeout=30):
    """不经过 shell 执行命令，含空格的 Windows 路径也能正确处理。"""
    try:
        result = subprocess.run(args, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout)
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


def ensure_project_venv():
    """拒绝向系统 Python 或其他项目的虚拟环境安装依赖。"""
    expected = C.VENV_DIR.resolve()
    if sys.prefix != sys.base_prefix and Path_equal(sys.prefix, expected):
        return
    python = expected / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    print("当前解释器：", sys.executable, flush=True)
    if not python.exists():
        print("创建项目虚拟环境：", expected, flush=True)
        venv.EnvBuilder(with_pip=True).create(expected)
    print("切换至项目 .venv；请在 PyCharm 中也选择：", python, flush=True)
    raise SystemExit(subprocess.call([str(python), str(C.ROOT / "check_env.py")]))


def Path_equal(left, right):
    """规范化路径后比较，兼容 Windows 路径大小写。"""
    return os.path.normcase(os.path.realpath(left)) == os.path.normcase(os.path.realpath(right))


def driver_probe():
    """同时检查 nvidia-smi 与 CUDA 驱动 API；不依赖 nvcc 或完整 Toolkit。"""
    command = shutil.which("nvidia-smi")
    result = {"ok": False, "gpus": [], "driver_api": None}
    if command:
        code, out, err = run_command([command, "--query-gpu=name,driver_version,memory.total",
                                     "--format=csv,noheader,nounits"])
        print("nvidia-smi：", out or err or f"退出码 {code}")
        if code == 0:
            for row in csv.reader(out.splitlines()):
                if len(row) == 3:
                    result["gpus"].append(dict(zip(("name", "driver", "memory_mib"),
                                                  (item.strip() for item in row))))
            result["ok"] = bool(result["gpus"])
    else:
        print("未找到 nvidia-smi；继续检查 CUDA 驱动 API。")
    try:
        lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        version = ctypes.c_int()
        init_code = lib.cuInit(0)
        version_code = lib.cuDriverGetVersion(ctypes.byref(version))
        result["driver_api"] = version.value if version_code == 0 else None
        result["driver_init_code"] = init_code
        print(f"CUDA 驱动 API：cuInit={init_code}，最高支持版本编码={version.value}")
        if not result["ok"] and init_code == 0:
            count = ctypes.c_int()
            lib.cuDeviceGetCount(ctypes.byref(count))
            for ordinal in range(count.value):
                name, memory = ctypes.create_string_buffer(256), ctypes.c_size_t()
                name_code = lib.cuDeviceGetName(name, len(name), ordinal)
                memory_code = lib.cuDeviceTotalMem_v2(ctypes.byref(memory), ordinal)
                if name_code == 0 and memory_code == 0:
                    print(f"驱动 API 检测 GPU {ordinal}: {name.value.decode(errors='replace')}，{memory.value / 1024**3:.3f} GiB")
            print("nvidia-smi / NVML 异常，无法可靠读取实际驱动版本号；上面是 CUDA API 支持版本。")
    except OSError as exc:
        print("无法加载 NVIDIA CUDA 驱动库：", exc)
    return result


def torch_probe():
    """用新 Python 进程检测，安装后不会继续使用内存中的旧 torch 模块。"""
    script = '''import json
r = {"installed": False}
try:
 import torch
 r = {"installed": True, "version": str(torch.__version__),
      "runtime": torch.version.cuda, "available": torch.cuda.is_available()}
 if r["available"]:
  p = torch.cuda.get_device_properties(0)
  a = torch.tensor([1., 2., 3.], device="cuda")
  value = (a * a).sum().item()
  torch.cuda.synchronize()
  r.update(name=p.name, memory_gib=p.total_memory / 1024**3, result=value)
  if value != 14.0: raise RuntimeError("CUDA 计算结果错误")
 print(json.dumps(r))
except Exception as e:
 r["error"] = repr(e)
 print(json.dumps(r))
'''
    code, out, err = run_command([sys.executable, "-X", "utf8", "-c", script], timeout=120)
    if err:
        print("PyTorch 诊断输出：", err)
    try:
        return json.loads(out.splitlines()[-1])
    except (ValueError, IndexError):
        return {"installed": False, "error": f"退出码 {code}；{out}；{err}"}


def driver_tuple(text):
    """例如把驱动版本 560.76 变成可比较的整数元组。"""
    try:
        return tuple(int(x) for x in text.split(".")[:2])
    except ValueError:
        return (0, 0)


def choose_cuda_build(driver):
    """根据驱动保守选择官方 wheel；无法读取驱动时明确说明兼容性未知。"""
    win = os.name == "nt"
    versions = [driver_tuple(g["driver"]) for g in driver["gpus"]]
    if versions:
        version = min(versions)
        minimum = C.CUDA_11_MIN_WINDOWS_DRIVER if win else C.CUDA_11_MIN_LINUX_DRIVER
        if version < minimum:
            print("驱动过旧，连 CUDA 11.8 的最低兼容要求也未满足。")
            print("需要你确认后自行更新系统 NVIDIA 驱动；本程序不会安装驱动。")
            return None
        new_min = C.CUDA_NEW_WINDOWS_DRIVER if win else C.CUDA_NEW_LINUX_DRIVER
        return C.CUDA_BUILD_NEW if version >= new_min else C.CUDA_BUILD_FALLBACK
    if (driver.get("driver_api") or 0) >= 12060 and driver.get("driver_init_code") == 0:
        return C.CUDA_BUILD_NEW
    print("驱动状态未确认：仅尝试较保守的 CUDA 11.8 wheel，安装成功不代表 GPU 可用。")
    return C.CUDA_BUILD_FALLBACK


def pip_install(packages, index=None, reinstall=False):
    """所有安装都使用当前 .venv 的 python -m pip；失败保留真实原因。"""
    args = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
            "--timeout", str(C.PIP_TIMEOUT), "--retries", str(C.PIP_RETRIES)]
    if index:
        args += ["--index-url", index]
    if C.PIP_NO_CACHE:
        args += ["--no-cache-dir"]
    if reinstall:
        args += ["--force-reinstall"]
    args += list(packages)
    print("执行安装：", subprocess.list2cmdline(args), flush=True)
    try:
        completed = subprocess.run(args, timeout=C.PIP_TOTAL_TIMEOUT)
        if completed.returncode:
            print("安装失败，pip 退出码：", completed.returncode)
            return False
        return True
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("安装失败：", exc)
        return False


def main():
    """检测 → 必要时修复 → 新进程复检 → 实际 CUDA Tensor 运算。"""
    ensure_project_venv()
    print("Python：", sys.version, "\n解释器：", sys.executable)
    print("系统：", platform.platform())
    driver = driver_probe()
    before = torch_probe()
    print("安装前 PyTorch 检测：", before)
    repaired = False
    install_ok = True
    if not before.get("available"):
        if before.get("installed") and before.get("runtime") is None:
            print("诊断：当前是 CPU-only PyTorch。")
        elif before.get("runtime"):
            print("诊断：已安装 CUDA PyTorch，但 GPU 初始化失败；检查上述驱动状态。")
        else:
            print("诊断：PyTorch 未安装或导入失败。")
        # 已有 CUDA 构建且驱动异常时，重复下载相同 wheel 无法修复驱动。
        need_install = not before.get("runtime") or driver["ok"]
        build = choose_cuda_build(driver)
        if need_install and build and C.AUTO_INSTALL:
            install_ok = pip_install([f"torch=={C.TORCH_VERSION}"],
                                     f"https://download.pytorch.org/whl/{build}",
                                     reinstall=bool(before.get("installed")))
            repaired = install_ok
    if C.AUTO_INSTALL:
        install_ok = pip_install(C.EXTRA_DEPENDENCIES, C.PYPI_INDEX) and install_ok
    dep_code, dep_out, dep_err = run_command([sys.executable, "-X", "utf8", "-c",
        "import numpy, tokenizers, matplotlib; print('numpy', numpy.__version__, 'tokenizers', tokenizers.__version__, 'matplotlib', matplotlib.__version__)"])
    print("其他依赖验证：", dep_out if dep_code == 0 else dep_err)
    install_ok = dep_code == 0 and install_ok
    after = torch_probe()
    print("\n最终检测：", json.dumps(after, ensure_ascii=False, indent=2))
    print("本次是否成功安装/修复 PyTorch：", repaired)
    if after.get("available") and after.get("result") == 14.0:
        print("GPU 实际运算成功。可继续运行 tokenizer_train.py。")
        if repaired:
            print("若 PyCharm 里已导入旧 torch，请停止旧进程并重新运行。")
        return 0 if install_ok else 1
    print("CUDA 不可用：禁止自动切换 CPU 进行正式预训练。")
    print("NVML/驱动错误需要在本机诊断；本程序未安装驱动，也未修改系统环境变量。")
    print("确认驱动与 GPU 可见后，请重新运行 check_env.py。")
    return 1


if __name__ == "__main__":
    C.setup_console()
    raise SystemExit(main())
