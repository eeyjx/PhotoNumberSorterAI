"""Package the Windows desktop application and its inference resources."""
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, copy_metadata

name = "AI_Number_Photo_Sorter_v3_1"
datas, binaries, hiddenimports = [], [], []
for package in ("paddleocr", "paddlex", "paddle", "cv2", "rapidocr", "onnxruntime", "ttkbootstrap"):
    data, binary, hidden = collect_all(package)
    datas.extend(data)
    binaries.extend(binary)
    hiddenimports.extend(hidden)

# PaddleX checks dependency versions at runtime, including OCR extra dependencies.
for distribution in ("paddleocr", "paddlex", "paddlepaddle", "rapidocr", "onnxruntime"):
    datas.extend(copy_metadata(distribution, recursive=True))

def runtime_file(destination):
    path = destination.replace("\\", "/").lower()
    return not (path.startswith("paddle/include/") or path.endswith((".h", ".hpp", ".cuh", ".lib")))

datas = [(src, dest) for src, dest in datas if runtime_file(dest + "/" + Path(src).name)]
a = Analysis(
    ["app_entry.py"], pathex=[SPECPATH], binaries=binaries, datas=datas,
    hiddenimports=hiddenimports, hookspath=[], runtime_hooks=[], excludes=[],
    noarchive=False,
)
# Hooks can add files after the initial collection; filter the final TOCs as well.
a.datas = [entry for entry in a.datas if runtime_file(entry[0])]
a.binaries = [entry for entry in a.binaries if runtime_file(entry[0])]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name=name,
          debug=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name=name)
