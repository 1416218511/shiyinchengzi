# 拾音成字

本地离线语音转字幕工具。导入音频或视频，直接出带时间轴的字幕，支持 TXT / SRT / VTT / JSON / ASS 五种导出格式。识别全程在本机完成，音视频不上传、不联网。

![转写页 · 深色主题 · 自动分出三个说话人](docs/screenshots/ui-asr-dark.png)

## 界面

**转写页（浅色）**：左边波形、播放头、区间截取和引擎选择，右边逐句结果，点句子直接改字。

![转写页 · 浅色主题](docs/screenshots/ui-asr-light.jpg)

**模型库**：七个模型一屏排开，每个都标了体积、速度、显存占用和适用素材，点「下载」补齐，删掉目录也能自动识别回来。

![模型库](docs/screenshots/ui-models.jpg)

**设置 · 运行组件**：CUDA 加速（cu128 / cu118）一键装、一键卸，装在哪都行；VibeVoice 的精度按显存选 4bit / 8bit / bf16。

![设置 · 运行组件](docs/screenshots/ui-settings-gpu.jpg)

## 三种引擎怎么选

同一段 3 分 27 秒中文素材（408 字），三个引擎各跑一遍，逐字比对：

![三种引擎转写准确率对比](docs/screenshots/bench-accuracy.png)

对号入座：

![模型选择 · 按场景挑](docs/screenshots/model-picker.png)

数据来自本机实测（RTX 5050，VibeVoice 取 8B / 4bit），不是公开榜单调分，只作横向参考。一句话记法：**有 N 卡、要交成品字幕 → VibeVoice；没独显或只有 A 卡 → SenseVoice；外语或小语种 → Whisper medium。**

## 功能

- **三种识别引擎**，按素材切换
  - Whisper（faster-whisper / CTranslate2）：tiny、base、small、medium、large-v3 五档，中英日韩等 99 种语言
  - SenseVoice 中文增强：中文标点、数字、断句更规整，纯 CPU 推理，不占显存
  - VibeVoice（可选）：60 分钟长音频单次处理，输出说话人 + 时间戳
- **中文标点自动补全**：FunASR ct-punc 本地推理，转完直接是可读稿
- **波形预览与区间截取**：只转你需要的那一段，不浪费算力
- **对轴**：已有字幕与音频重新对齐，修偏移
- **说话人标签**：多人素材可按人分开导出
- **本地 HTTP API**：`启动API服务.bat` 起服务，供其他程序调用，接口见 `API接口说明.md`
- **深浅双主题**、侧栏显存监控、CUDA 加速可选下载（cu128 / cu118，装在哪都能一键卸载）

## 系统要求

- Windows 10 / 11 64 位
- 成品包自带 Python 3.12 运行时，无需另装环境
- GPU 加速可选：NVIDIA 显卡 + 显卡驱动。软件内点「下载并启用 GPU 加速」即可，不装则全程 CPU，功能不受影响

## 下载成品

到 [Releases](../../releases) 下载 `ShiyinChengzi-v1.0.0-win64.zip`（1.46 GB）。解压后双击 `拾音成字.exe`，绿色免安装。

包内自带 Python 3.12 运行时，以及 SenseVoice 中文增强（894 MB）、Whisper tiny、FunASR 标点模型，解压就能转。没带 VibeVoice-ASR 8B（15.5 GB，需 NVIDIA 显卡）和 CUDA 加速组件，需要时进「模型库」页和「设置 → 运行组件」按需下载，也可以自行下载后放进 `models` 目录。

## 从源码运行

需要 Python 3.12 与以下依赖：

```bash
pip install PySide6 onnxruntime ctranslate2 faster-whisper numpy jieba
```

然后在项目根目录：

```bash
python app/run.py
```

模型需自行放到 `models` 下：`whisper/`、`sensevoice/`、`punctuation/`、`vibevoice/`。各模型的来源、版本与许可见 `模型来源与许可.txt`。

## 目录说明

```
app/          界面与识别逻辑（PySide6）
  run.py        启动入口
  ui.py         主窗口与各页面
  asr.py        识别内核封装
  preview.py    波形与源文件卡片
  theme.py      双主题与样式表
  gpu_pack.py   CUDA 组件下载与管理
models/       模型目录（不入库）
runtime/      内置 Python 运行时（不入库）
outputs/      转写历史与导出文件
logs/         运行日志
```

## 许可

- 本软件源码公开仅供学习与个人参考。商业使用、二次分发、集成到其他产品，请先联系作者获得授权。
- 第三方组件与模型许可见 `模型来源与许可.txt`。Whisper 为 MIT，SenseVoice 与标点模型为 Apache-2.0 系，VibeVoice 为 MIT，Qt / PySide6 为 LGPLv3，均允许商业分发，但需保留各自的许可声明。