# R11 極弱說話聲試聽與署名

[播放 33 秒試聽](Voice-Hunter-R11-demo.mp3) · [重建程式](demo.py)

每組依次播放原混音、R11 提取結果及乾淨朗讀各 5 秒，段間隔半秒，組間隔 1 秒。R10 對兩組均拒絕輸出。兩段的輸出 SI-SDR 都仍低於 0 dB，尤其第二段。可比較參考朗讀，留意還剩多少背景聲、哪些字音遭削弱。達到相對改善門檻不能保證語句清晰可辨。

| 原混音 | R11 | 參考 | 場景 | SI-SDR 提升 | 輸出 SI-SDR |
| --- | --- | --- | --- | ---: | ---: |
| 0:00 | 0:05.5 | 0:11 | 英語男聲與直升機 | +13.99 dB | −5.40 dB |
| 0:17 | 0:22.5 | 0:28 | 普通話女聲與柴火 | +4.00 dB | −13.22 dB |

這兩組選自額外製作的 60 組示範混音。每段使用一段 R11 朗讀，搭配曾在 R9 使用的 ESC-10 背景，人聲均比背景低 18 dB。只收入 R10 拒絕且 R11 提升達 3 dB 的兩組。示範特意挑選達標案例，沒有增添獨立錄音，也沒有計入 R11 評測。

## 來源

- 0:00 使用 Google FLEURS [英語朗讀](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us/audio) 10010138729160973689 與 senorstudy 的 [Helicopter - inside - Takeoff](https://freesound.org/people/senorstudy/sounds/177957/)，Freesound 原作標為 [CC0](https://creativecommons.org/publicdomain/zero/1.0/)。
- 0:17 使用 Google FLEURS [普通話朗讀](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/audio) 4814622125977804708 與 pcaeldries 的 [FireBurning_v2.wav](https://freesound.org/people/pcaeldries/sounds/30322/)，Freesound 原作標為 CC BY。

[Google FLEURS](https://huggingface.co/datasets/google/fleurs)（Conneau 等）採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。背景取自 Karol J. Piczak 整理的 [ESC-10](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6)，採用 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。檔案下載位址、來源及 SHA-256 見[朗讀清單](sources_speech.csv)和[背景清單](../round9/noise_sources.csv)。

原錄音經重採樣、取中央 5 秒、去直流、混音、分軌及 MP3 編碼。試聽另調整每段的播放音量，目標均方根振幅 0.065、峰值不超過 0.9，首尾各加 10 毫秒淡入淡出。表格使用播放處理與壓縮前的波形。

## 重建

從專案根目錄執行，需要 R9 環境聲和 R11 朗讀快取、兩套已安裝的分軌模型、FFmpeg、NumPy 和 ONNX Runtime。可用 `--noise` 和 `--speech` 指定快取目錄。請選用新的輸出路徑。

```sh
python -m benchmarks.round11.demo --out results/replay-r11-demo.mp3
```
