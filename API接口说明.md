# 拾音成字 · 本地 API（v1）

给网页、Python、按键精灵、剪辑脚本等外部程序调用的 HTTP 接口。服务独立进程运行，不影响桌面软件。

## 启动

双击 `启动API服务.bat`（或用命令行 `runtime\python\python.exe api_server.py`）。

- 默认地址：`http://127.0.0.1:8765`
- 自测台（浏览器直接打开）：`http://127.0.0.1:8765/`
- 接口描述：`http://127.0.0.1:8765/openapi.json`（可直接导入 Postman / Apifox）
- 换端口：`api_server.py --port 9000`，或改 `config.json` 的 `api_port`
- 关掉那个控制台窗口，服务就停了

## 接口一览

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/health` | 服务状态：是否忙、排队数、模型是否已加载 |
| POST | `/v1/transcribe` | 音频/视频 → 字幕 |
| POST | `/v1/align` | 音频/视频 + 文稿 → 按真实时间点分行 |
| POST | `/v1/script` | 只有文稿 → 按语速估时间轴 |
| POST | `/v1/punctuate` | 纯文字 → 补标点 |

## 三种传参方式

1. **表单上传**（网页用这种）：`multipart/form-data`，文件字段名 `file`（也认 `audio` / `video`），其余参数当普通字段。
2. **本机路径**（自己软件用这种，不传字节，最快）：`application/json`，`{"path": "D:\\素材\\a.mp4", "text": "文稿……"}`。
3. **原始字节体**：`Content-Type: audio/mpeg` 或 `video/mp4`，直接发文件内容。

## 参数

通用：

| 参数 | 说明 |
| --- | --- |
| `format` | `json`（默认）/ `srt` / `vtt` / `ass` / `txt`；非 json 时直接返回文件流 |

转写 `/v1/transcribe`：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `engine` | `whisper` | `whisper` 或 `sense`（SenseVoice，中文快） |
| `model` | `medium` | `tiny` / `base` / `small` / `medium` / `large-v3` |
| `language` | `auto` | `zh` / `en` / `ja` / `ko` / `ru` / `fr` / `de` / `es` |
| `hotwords` | 空 | 术语表，逗号分隔 |
| `start` / `end` | 0 / 结尾 | 只转某一段，单位秒 |
| `punct` | `true` | 自动补标点 |
| `refine` | `true` | 长句再切短（一句话一行） |
| `max_len` | 22 | 切句的最大字数 |

对轴 `/v1/align`：`text`（必填，校对稿全文）、`model`、`language`、`max_chars`（默认 16）、`min_dur`、`max_dur`、`hold`、`hotwords`、`format`。

估时间轴 `/v1/script`：`text`（必填）、`rate`（字/秒，默认 4.3）、`max_chars`、`min_dur`、`max_dur`、`gap`、`format`。

## 返回

```json
{
  "ok": true,
  "data": {
    "engine": "whisper",
    "language": "zh",
    "duration": 39.81,
    "text": "全文……",
    "segments": [
      {"start": 0.05, "end": 3.52, "text": "这是一对年过九旬的老夫妇。", "conf": -0.41}
    ],
    "elapsed": 5.45,
    "file": "测试的.mp3",
    "model": "base"
  }
}
```

对轴多返回 `match`（匹配率 0~1）。出错时返回 `{"ok": false, "error": "原因", "code": 400}`，HTTP 状态码同步。

## 示例

命令行（curl）：

```bash
curl -X POST http://127.0.0.1:8765/v1/transcribe ^
  -F "file=@D:\素材\a.mp4" -F "model=medium" -F "format=srt" -o a.srt
```

本机路径（不传文件，直接读盘）：

```bash
curl -X POST http://127.0.0.1:8765/v1/transcribe ^
  -H "Content-Type: application/json" ^
  -d "{\"path\":\"D:\\\\素材\\\\a.mp4\",\"model\":\"medium\"}"
```

网页（同源，浏览器不拦；跨域已开 CORS）：

```js
const fd = new FormData();
fd.append('file', input.files[0]);
fd.append('model', 'medium');
const res = await fetch('http://127.0.0.1:8765/v1/transcribe', {method: 'POST', body: fd});
const {data} = await res.json();
console.log(data.segments);
```

Python：

```python
import requests
r = requests.post("http://127.0.0.1:8765/v1/align",
                  files={"file": open(r"D:\素材\a.mp4", "rb")},
                  data={"text": open(r"D:\稿子.txt", encoding="utf-8").read(),
                        "model": "medium", "format": "srt"}, timeout=1800)
open("out.srt", "wb").write(r.content)
```

## 规则与上限

- **串行排队**：识别任务一个一个跑，模型只加载一次；队列满（默认 3）返回 `429`。
- **超时**：单任务默认 1800 秒，超时会主动让任务停下并返回 `504`。
- **体积**：单次上传默认上限 2048 MB。
- **只读本机**：默认只听 `127.0.0.1`。要给局域网用，改 `config.json`：
  `{"api_host": "0.0.0.0", "api_token": "自己设一串密码"}`，调用时带请求头 `X-API-Token`。
  也可以用环境变量临时覆盖：`set SHIYIN_API_TOKEN=xxx` 再启动。
- **不影响主体**：服务是独立进程，界面照常使用；服务崩了、卡了，桌面软件不受影响。

## 支持的格式

音频：wav、mp3、flac、m4a、ogg、aac、wma、opus、aiff、amr
视频：mp4、mov、mkv、avi、flv、webm、m4v、wmv、mpg、mpeg、ts（读里面的音轨；要对轴看画面请用界面）