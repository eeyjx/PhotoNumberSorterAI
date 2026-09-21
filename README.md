# PhotoNumberSorterAI

**AI 编号照片分类器 · AI Number Photo Sorter**

Windows 桌面工具：识别照片中的编号，按照人工核查的 CSV 映射自动归档。
A Windows desktop tool that reads identifiers in photos and organizes images using a verified CSV mapping.

[中文](#中文) · [English](#english)

## 中文

### 程序做什么

导入一份包含“目标分组、编号”的 CSV，选择照片目录，程序会用本地 OCR 识别照片中的编号，再将照片复制或移动到对应分组文件夹。适用于设备铭牌、编号挂牌等照片整理场景。

- **人工 CSV 驱动**：支持数字和字母数字混合编号，例如 `1836`、`D016`、`D1000`、`DI51`。
- **编号定位**：红字小目标定位、倾斜文字拉正、高分辨率分块搜索，以及手动框选搜索范围。
- **本地识别**：结合 RapidOCR 和 PaddleOCR，使用 CSV 中的有效编号辅助匹配。
- **冲突检查**：同一编号属于多个分组时标记冲突，交给人工复核。
- **整理与报告**：支持先分析后整理、复制或移动原图，并生成识别结果和映射报告。
- **中英界面**：通过窗口右上角的语言选择器切换；任务运行时需等待完成后切换。

支持 JPG、JPEG、PNG、BMP、WebP、TIFF、HEIC 和 HEIF 图片。

### 安装与启动

1. 安装 **64 位 Python 3.11**，安装时勾选 **Add Python to PATH**。
2. 下载并解压本仓库，或使用 Git 克隆。
3. 双击 `setup_windows.bat`，等待虚拟环境和依赖安装完成。
4. 双击 `run_windows.bat` 打开程序。

安装依赖及首次加载部分 OCR 模型需要联网，后续识别在本机执行。安装脚本使用 Paddle 官方 CPU 软件源；Paddle 模型源默认设为 BOS，可通过 `PADDLE_PDX_MODEL_SOURCE` 环境变量调整。照片不会由本程序上传到云端 OCR 服务。

### 准备 CSV

CSV 第一行必须包含 `group,code` 两列，一行对应一个编号：

```csv
group,code
004,D016
004,1836
014,DI51
024,D1000
```

`group` 为目标文件夹名称，`code` 为人工核查过的编号。建议保存为 UTF-8 CSV，并在表格软件中将编号列设为文本，避免丢失前导零。可使用仓库中的 `编号映射_模板.csv`，也可在程序中点击“生成模板”。

### 使用步骤

1. 点击“选择并导入”，加载人工核查后的分类 CSV。
2. 选择“待分类照片”和“输出目录”。
3. 保持“复制原图”及自动定位开启；必要时框选编号搜索区域。
4. 点击“一键分析并分类”。也可先点击“仅分析照片”，查看结果后再“执行分类”。
5. 检查输出目录中的分组、待人工确认文件夹和报告。

输出示意：

```text
输出目录/
├── 004/
├── 014/
├── 024/
├── 待人工确认/
│   ├── 编号冲突/
│   ├── 编号不在要求中/
│   ├── 未识别编号/
│   └── 识别错误/
└── 报告/
    ├── 编号映射.csv
    ├── 编号映射.json
    └── 照片识别结果.csv
```

OCR 结果受清晰度、光照、角度及编号尺寸影响，重要数据请复核。“移动原图”会改变源文件位置；首次使用建议选择默认的复制模式。

### 构建 Windows 程序

完成安装后双击 `build_windows.bat`。输出文件为：

```text
dist/AI_Number_Photo_Sorter_v3_1/AI_Number_Photo_Sorter_v3_1.exe
```

分发时请复制整个 `AI_Number_Photo_Sorter_v3_1` 文件夹，包括 `_internal`。目标电脑无需安装 Python，但首次使用部分模型仍可能需要联网下载。

## English

### What it does

Import a CSV containing destination groups and verified identifiers, then select a photo folder. The application reads identifiers with local OCR and copies or moves each image into its matching group folder. It is designed for organizing equipment plates, numbered tags, and similar photos.

- **Verified CSV mapping**: supports numeric and alphanumeric identifiers such as `1836`, `D016`, `D1000`, and `DI51`.
- **Code localization**: detects small red identifiers, rectifies tilted text, searches high-resolution image tiles, and supports a manually selected search region.
- **Local recognition**: combines RapidOCR and PaddleOCR with the valid identifiers from your CSV to assist matching.
- **Conflict detection**: flags identifiers assigned to multiple groups for manual review.
- **Organization and reports**: analyze before sorting, copy or move originals, and export recognition and mapping reports.
- **Bilingual interface**: switch Chinese and English using the selector in the upper-right corner when no task is running.

Supported formats: JPG, JPEG, PNG, BMP, WebP, TIFF, HEIC, and HEIF.

### Install and launch

1. Install **64-bit Python 3.11** and enable **Add Python to PATH**.
2. Download and extract this repository, or clone it with Git.
3. Double-click `setup_windows.bat` to create the virtual environment and install dependencies.
4. Double-click `run_windows.bat` to start the application.

Internet access is needed for installation and the initial download of some OCR models. Recognition runs locally. The setup script uses Paddle's official CPU package index; the default Paddle model source is BOS and can be changed with the `PADDLE_PDX_MODEL_SOURCE` environment variable. The application does not upload photos to a cloud OCR service.

### Prepare the CSV

Use the column headers `group,code`, with one identifier per row:

```csv
group,code
004,D016
004,1836
014,DI51
024,D1000
```

`group` is the destination folder and `code` is the verified identifier. Save as UTF-8 CSV and treat identifier columns as text in spreadsheet software to preserve leading zeros. Use the included `编号映射_模板.csv`, or click **Create Template** in the application.

### Workflow

1. Click **Select & Import** to load the verified mapping CSV.
2. Select **Photos to Sort** and an **Output Folder**.
3. Keep **Copy originals** and automatic localization enabled; select a search region if needed.
4. Click **Analyze & Sort**, or use **Analyze Only**, review the results, and then **Sort Files**.
5. Review the group folders, manual-review folders, and generated reports.

Output group folders use your CSV group names. The `待人工确认` folder contains conflicts, unknown identifiers, unrecognized images, and recognition errors. The `报告` folder contains CSV/JSON mapping files and the recognition-results CSV. These output names remain in Chinese regardless of the selected interface language.

Accuracy depends on image clarity, lighting, angle, and identifier size. Review important results. **Move originals** changes the location of source files; the default copy mode is recommended for the first run.

### Build a Windows application

After installation, double-click `build_windows.bat`. The executable is created at:

```text
dist/AI_Number_Photo_Sorter_v3_1/AI_Number_Photo_Sorter_v3_1.exe
```

Distribute the entire `AI_Number_Photo_Sorter_v3_1` folder, including `_internal`. Python is not required on the target computer, although some models may need an initial internet download.
