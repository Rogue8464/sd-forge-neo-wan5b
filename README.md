# sd-forge-neo-wan5b

[English](#english) | [繁體中文](#繁體中文)

---

## English

An extension for `sd-webui-forge-classic` (`neo` branch) that adds independent model-class support for **Wan 2.2 TI2V-5B** (both **T2V** and **I2V**).

Using a non-invasive registration architecture (`WAN_5B` / `WAN22_TI2V_5B` / `Wan5B`), this extension operates without modifying Forge Neo core files and leaves the native Wan 2.1 / 2.2 14B pipelines untouched while adding:

- **Dedicated 5B DiT Detection**: Matches `patch_embedding.weight` (`[3072, 48, 1, 2, 2]`) and registers `WAN22_TI2V_5B` ahead of `WAN21_T2V` in `huggingface_guess.model_list` so 5B checkpoints are never hijacked by 14B rules.
- **48-Channel `WanVAE48` & Forge VAE Patcher Alignment**: Ported from ComfyUI `vae2_2.py` (`z_dim=48`, `patch_size=2`, `4×16×16` spatiotemporal compression, `temperal_downsample=[False, True, True]`) with full 48-dimensional `latents_mean` / `latents_std`, low-VRAM single-frame `strip_apply`, chunked `unpatchify` decoding, and automatic `output_channels=3` / `16×` tiled decode calibration.
- **Independent `Wan5B` Diffusion Engine**: Replaces 14B's 16/36-channel assertions and `concat_latent` channel concatenation with single-model TI2V support (no High/Low noise Refiner needed) and sets `opt_f=16` / `opt_C=48` automatically.
- **TI2V First-Frame Replacement & Per-Frame Timesteps**: Locks frame 0 to the encoded input image latent during I2V denoising and on the final sampler output, while passing per-frame timesteps (`t = 0` for frame 0).

### Showcase (v1.0)

| Text-to-Video (T2V) | Image-to-Video (I2V) |
| :---: | :---: |
| ![T2V 5B Screenshot](assets/t2v_5B.jpeg) | ![I2V 5B Screenshot](assets/i2v_5B.jpeg) |
| [Watch / Download T2V Output (`t2v_5B.mp4`)](assets/t2v_5B.mp4) | [Watch / Download I2V Output (`i2v_5B.mp4`)](assets/i2v_5B.mp4) |

### Installation

Clone this repository into Forge Neo's `extensions/` folder and restart the WebUI:

```bash
cd <sd-webui-forge-classic>/extensions
git clone https://github.com/Rogue8464/sd-forge-neo-wan5b.git
```

On startup, `install.py` automatically checks and installs `einops`. When loaded successfully, you will see:

```text
[sd-forge-wan5b] Successfully registered independent model class: WAN_5B (Wan 2.2 TI2V-5B)
```

### Language Configuration (English / Traditional Chinese)

Both the UI and terminal logs support English (default) and Traditional Chinese. Configure it in Forge Neo's `webui-user.bat` via `--wan5b-lang`:

```bat
:: English (default)
set COMMANDLINE_ARGS=--wan5b-lang en

:: Traditional Chinese (accepts zh / zh-TW / zh-Hant)
set COMMANDLINE_ARGS=--wan5b-lang zh
```

You can also set the `WAN5B_LANG=zh` environment variable. Locale files are stored externally in `locales/en.json` and `locales/zh.json`.

### Required Model Files & Paths

| Component | Recommended Filename | Forge Neo Directory |
| :--- | :--- | :--- |
| **DiT Checkpoint** | `wan2.2_ti2v_5B_fp16.safetensors` (or quantized / GGUF) | `models/Stable-diffusion/` or `models/Diffusion/` |
| **48ch VAE** | `wan2.2_vae.safetensors` | `models/VAE/` |
| **Text Encoder** | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (or fp16/bf16) | `models/text_encoder/` |

> [!NOTE]
> Wan 2.2 TI2V-5B is a **single unified model** supporting both Text-to-Video (T2V) and Image-to-Video (I2V). Do not configure the 14B High/Low Noise Refiner pair.

### Recommended Generation Settings

- **Resolution**: Width and height must be multiples of **16** (hard requirement for the 48ch VAE); multiples of **32** (e.g. `1280×704`, `704×1280`, `512×512`) are recommended to align cleanly with DiT `patch_size=(1, 2, 2)`. Auto-alignment is enabled by default in the extension UI.
- **Frames**: Must follow `4k + 1` (e.g. `49`, `81`, `121`).
- **Shift**: Official recommendation is `5.0` (automatically applied when a `WAN_5B` model is loaded).
- **Steps / CFG**: `20–50` steps, `CFG 5.0`.

### Project Structure

```text
sd-forge-neo-wan5b/
├── LICENSE                      # AGPL-3.0 License
├── README.md
├── install.py
├── preload.py                   # Registers --wan5b-lang CLI flag for webui-user.bat
├── assets/                      # T2V & I2V screenshots and sample MP4 outputs
│   ├── t2v_5B.jpeg
│   ├── t2v_5B.mp4
│   ├── i2v_5B.jpeg
│   └── i2v_5B.mp4
├── locales/
│   ├── en.json                  # English locale (default)
│   └── zh.json                  # Traditional Chinese locale
├── scripts/
│   └── wan5b_extension.py       # Forge Neo startup hook & UI accordion
├── wan5b_core/
│   ├── __init__.py
│   ├── i18n.py                  # External JSON i18n loader & CLI/env detection
│   ├── architecture.py          # WAN5BConfig, WAN22_TI2V_5B detection & 48ch Wan22LatentFormat
│   ├── vae_48ch.py              # 48-channel WanVAE48 (4x16x16 spatiotemporal compression)
│   ├── engine.py                # Independent ForgeDiffusionEngine (Wan5B) & VAE patcher calibration
│   ├── sampler_patch.py         # Non-invasive Forge Neo hooks & TI2V first-frame conditioning
│   └── utils.py                 # 16/32 resolution alignment & latent shape helpers
└── tests/
    └── test_wan5b_core.py       # Core unit tests (16 tests)
```

### Running Unit Tests

```bash
uv run --python 3.13 --with pytest --with torch --with einops pytest tests/test_wan5b_core.py -v
```

### References

This project references code and model specifications from the following repositories:

- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) — 48-channel Wan 2.2 VAE (`vae2_2.py`), 48-dim latent normalization (`latent_formats.py`), and `Wan22ImageToVideoLatent` conditioning logic.
- [Haoming02/sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic) — Forge Neo (`neo` branch) loader, `huggingface_guess`, `Wan` diffusion engine, and CLI argument hooks.
- [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) — Official Wan 2.2 TI2V-5B architecture and inference configuration (`wan_ti2v_5B.py`).

### License

Released under the [GNU AGPLv3](LICENSE).

---

## 繁體中文

為 `sd-webui-forge-classic`（`neo` 分支）提供 **Wan 2.2 TI2V-5B** 獨立模型分類支援的擴充插件（同時支援 **T2V** 與 **I2V**）。

本插件採用非侵入式的獨立註冊架構（`WAN_5B` / `WAN22_TI2V_5B` / `Wan5B`），在不修改 Forge Neo 核心檔案、不影響原生 Wan 2.1 / 2.2 14B 管線的前提下，補齊：

- **5B DiT 獨立偵測**：透過 `patch_embedding.weight`（`[3072, 48, 1, 2, 2]`）在 `huggingface_guess.model_list` 中於 `WAN21_T2V` 之前精準分流，避免被 14B 規則攔截。
- **48 通道 `WanVAE48` 與 Forge VAE Patcher 校正**：移植自 ComfyUI `vae2_2.py`（`z_dim=48`、`patch_size=2`、`4×16×16` 時空壓縮、`temperal_downsample=[False, True, True]`），內建 48 維 `latents_mean` / `latents_std`、單幀低顯存 `strip_apply`、多幀分塊 `unpatchify` 解碼，並自動校正 `output_channels=3` 與 `16×` Tiled Decode 倍率。
- **獨立 `Wan5B` Diffusion Engine**：移除 14B 的 16/36 通道限制與 `concat_latent` 拼接邏輯，支援單一模型（無需 Refiner）並自動設定 `opt_f=16` / `opt_C=48`。
- **TI2V 首幀鎖定與逐幀時間步**：於圖生影片去噪過程與採樣輸出階段將第 0 幀鎖定為編碼後的首幀 Latent，並傳遞逐幀 `timestep`（第 0 幀為 `0`）。

### 生成成果展示（v1.0）

| 文生影片（T2V） | 圖生影片（I2V） |
| :---: | :---: |
| ![T2V 5B 截圖](assets/t2v_5B.jpeg) | ![I2V 5B 截圖](assets/i2v_5B.jpeg) |
| [檢視／下載 T2V 生成影片（`t2v_5B.mp4`）](assets/t2v_5B.mp4) | [檢視／下載 I2V 生成影片（`i2v_5B.mp4`）](assets/i2v_5B.mp4) |

### 安裝方式

將本專案複製到 Forge Neo 的 `extensions/` 目錄下，重新啟動 WebUI 即可：

```bash
cd <sd-webui-forge-classic>/extensions
git clone https://github.com/Rogue8464/sd-forge-neo-wan5b.git
```

啟動時 `install.py` 會自動檢查並安裝必要依賴（`einops`），終端機出現以下訊息即代表掛載成功（預設英文，可切換中文）：

```text
[sd-forge-wan5b] Successfully registered independent model class: WAN_5B (Wan 2.2 TI2V-5B)
```

### 語言設定（中英雙語）

本插件的 UI 與終端機輸出皆支援英文（預設）與繁體中文，可直接在 Forge Neo 的 `webui-user.bat` 中透過 `--wan5b-lang` 參數切換：

```bat
:: 使用英文（預設）
set COMMANDLINE_ARGS=--wan5b-lang en

:: 切換為繁體中文（支援 zh / zh-TW / zh-Hant）
set COMMANDLINE_ARGS=--wan5b-lang zh
```

亦支援透過環境變數 `WAN5B_LANG=zh` 指定。語系檔位於 `locales/en.json` 與 `locales/zh.json`。

### 所需模型檔案與放置路徑

| 元件 | 建議檔案名稱 | Forge Neo 放置路徑 |
| :--- | :--- | :--- |
| **DiT 主模型** | `wan2.2_ti2v_5B_fp16.safetensors`（或量化 / GGUF 版本） | `models/Stable-diffusion/` 或 `models/Diffusion/` |
| **48ch VAE** | `wan2.2_vae.safetensors` | `models/VAE/` |
| **文字編碼器** | `umt5_xxl_fp8_e4m3fn_scaled.safetensors`（或 fp16/bf16） | `models/text_encoder/` |

> [!NOTE]
> Wan 2.2 TI2V-5B 為**單一混合模型**，同時支援文生影片（T2V）與圖生影片（I2V），不需要設定 14B 的 High / Low Noise Refiner 雙模型。

### 建議生成參數

- **解析度**：長寬必須為 **16 的倍數**（48ch VAE 硬性限制），建議對齊 **32 的倍數**（如 `1280×704`、`704×1280`、`512×512`）以完全匹配 DiT `patch_size=(1, 2, 2)`。插件 UI 預設已開啟自動對齊。
- **幀數（Frames）**：需滿足 `4k + 1`（例如 `49`、`81`、`121`）。
- **Shift**：官方建議 `5.0`（插件載入 `WAN_5B` 時會自動套用）。
- **Steps / CFG**：建議 `20–50` steps、`CFG 5.0`。

### 目錄結構

```text
sd-forge-neo-wan5b/
├── LICENSE                      # AGPL-3.0 授權條款
├── README.md
├── install.py
├── preload.py                   # 註冊 --wan5b-lang 啟動參數（供 webui-user.bat 使用）
├── assets/                      # T2V 與 I2V 介面截圖與生成結果 MP4
│   ├── t2v_5B.jpeg
│   ├── t2v_5B.mp4
│   ├── i2v_5B.jpeg
│   └── i2v_5B.mp4
├── locales/
│   ├── en.json                  # 英文語系檔（預設）
│   └── zh.json                  # 繁體中文語系檔
├── scripts/
│   └── wan5b_extension.py       # Forge Neo 啟動掛鉤與 UI 設定面板
├── wan5b_core/
│   ├── __init__.py
│   ├── i18n.py                  # 外置 JSON 雙語載入與參數偵測
│   ├── architecture.py          # WAN5BConfig、WAN22_TI2V_5B 偵測與 48 維 Wan22LatentFormat
│   ├── vae_48ch.py              # 48 通道 WanVAE48（4x16x16 時空壓縮）
│   ├── engine.py                # 獨立 ForgeDiffusionEngine（Wan5B）與 VAE Patcher 校正
│   ├── sampler_patch.py         # Forge Neo 動態掛鉤與 TI2V 首幀替換 / 逐幀時間步
│   └── utils.py                 # 16/32 倍數解析度對齊與 Latent 形狀計算
└── tests/
    └── test_wan5b_core.py       # 核心單元測試（16 項）
```

### 執行單元測試

```bash
uv run --python 3.13 --with pytest --with torch --with einops pytest tests/test_wan5b_core.py -v
```

### 參考專案（References）

本專案開發過程參考了以下開源專案的程式碼與模型規格：

- [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) — 48 通道 Wan 2.2 VAE（`vae2_2.py`）、48 維 Latent 正規化常數（`latent_formats.py`）與 `Wan22ImageToVideoLatent` 首幀條件注入邏輯。
- [Haoming02/sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic) — Forge Neo（`neo` 分支）模型載入器、`huggingface_guess`、`Wan` 引擎架構與啟動參數掛鉤介面。
- [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) — 官方 Wan 2.2 TI2V-5B 模型架構與推論參數設定（`wan_ti2v_5B.py`）。

### 授權條款

本專案採用 [GNU AGPLv3](LICENSE) 授權發布。
