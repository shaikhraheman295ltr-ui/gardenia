<div align="center">

# 🤍 Gardenia

**Who needs flowers when you can code them? A 3D gardenia bouquet built entirely in Python.**

<img src="assets/preview.gif" width="320" alt="Gardenia animation">

[![Live demo](https://img.shields.io/badge/▶_Live_demo-gardenia--one.vercel.app-000000?logo=vercel&logoColor=white)](https://gardenia-one.vercel.app)

**▶ Watch it live:** **[gardenia-one.vercel.app](https://gardenia-one.vercel.app)** — the bouquet plays right in your browser.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-3D%20math-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-rendering-5C3EE8?logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-video-007808?logo=ffmpeg&logoColor=white)

**Developed by [Suhail Khan](https://github.com/suhailxhan)**

</div>

---

## ✨ Features
- Three creamy-white gardenias and two twisted buds, each with four pinwheel layers of broad, waxy, asymmetric petals
- Ivory petals with green-cream bases, soft veins and waxy blotches
- Big glossy dark-green leaves with pale midribs and side veins
- Petals appear grain by grain, then unfold, with horizontal light streaks behind
- 1440 × 2560 (QHD) vertical video, 30 fps, 14 seconds
- `--width 540` renders a smaller, faster version for quick tests

## 📋 Requirements
| Tool | Purpose |
|---|---|
| Python 3.10 or newer | Runs the project |
| FFmpeg (on PATH) | Encodes the MP4 |
| NumPy, OpenCV | Installed from `requirements.txt` |
| VS Code (optional) | Plays the video inside the editor |

## ⚡ Quick setup (Windows)
```powershell
git clone <your-repo-url>
cd gardenia
.\setup.bat
```
`setup.bat` creates a virtual environment, installs the libraries, renders the video and, if VS Code is available, installs the player and opens it.

## 🛠️ Manual setup

### Windows
```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```
Reopen the terminal, then:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gardenia.py
```

### Linux / macOS
Install FFmpeg with your package manager, then:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python gardenia.py
```

## ▶️ Usage (Windows)
| Command | Result |
|---|---|
| [gardenia-one.vercel.app](https://gardenia-one.vercel.app) | Watch the live demo in your browser |
| `.\run.bat` | One-click: installs if needed, renders `gardenia.mp4`, opens it |
| `.\.venv\Scripts\python.exe gardenia.py` | Renders `gardenia.mp4` |
| `.\.venv\Scripts\python.exe gardenia.py --width 540` | Quick low-res render (`gardenia_540.mp4`) |
| `.\.venv\Scripts\python.exe gardenia.py --preview` | Saves three still frames |
| `.\.venv\Scripts\python.exe play.py` | Opens the video in VS Code |
| `.\.venv\Scripts\python.exe terminal_play.py` | Plays inside the terminal |

### VS Code player (no video controls)
```powershell
code --install-extension blue-rose-player.vsix --force
```
Then press `Ctrl + Shift + P` → **Reload Window**. The same player handles all the flower projects (`blue_rose`, `orchid`, `lily`, `rose`, `gardenia`).

## 📁 Project structure
```text
gardenia/
├── gardenia.py             # 3D model and renderer
├── play.py                  # play in VS Code
├── terminal_play.py         # play in the terminal
├── index.html               # live demo page (Vercel)
├── vercel.json              # static deployment config
├── blue-rose-player.vsix    # VS Code player extension
├── setup.bat                # one-click Windows setup
├── run.bat                  # one-click render + play
├── requirements.txt
├── assets/
│   ├── preview.gif
│   └── poster.jpg
└── README.md
```

## 🩹 Troubleshooting
| Problem | Fix |
|---|---|
| `ffmpeg` not found | Reopen the terminal, or add FFmpeg to PATH |
| `.venv\Scripts\python.exe` not found | Create the virtual environment again |
| `No module named cv2` | Use the Python inside `.venv` |
| Computer lags while rendering | Change `min(os.cpu_count(), 8)` to `4` in `main()` |

---
<div align="center">Developed by <b>Suhail Khan</b></div>
