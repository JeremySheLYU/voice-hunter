# R12 朗讀和環境聲評測素材

2026 年 12 月 12 日，從先前下載的公開壓縮檔另選 **60 段朗讀及 60 段環境聲**，單聲道 WAV 共 68,849,480 位元組。這次按來源、分類、長度及音訊相似度選樣，未用人聲模型篩選。這 120 個來源可組成 60 對受控混音。不同訊噪比會重用同一對來源，應按配對逐一比較版本，不宜把它們當作相互獨立的錄音。

## 組成和使用範圍

[朗讀清單](sources_speech.csv)取自 FLEURS 的 dev 分割，粵語、普通話和英語各 20 段，每種語言按資料集標籤各取 10 段女聲、10 段男聲。原始取樣率為 16 kHz，時長 5.10 至 31.74 秒，供評測的是中央 5 秒。部分英語的原始音量很低，中央 5 秒最低 RMS 為 −65.454 dBFS。這批是朗讀，歌唱和現場錄音須分開評估。

[環境聲清單](sources_noise.csv)包含 60 個不同的 Freesound 錄音 ID，均為 44.1 kHz、長 5 秒。選樣時保留蟋蟀與其他昆蟲的獨立類別，增加手鋸及飛機以檢查持續噪音的誤判。與 R11 的類別比例不同。

| 背景 | 段數 | 背景 | 段數 |
| --- | ---: | --- | ---: |
| 蟋蟀 | 9 | 飛蟲 | 5 |
| 手鋸 | 8 | 飛機 | 8 |
| 引擎 | 5 | 吸塵機 | 6 |
| 洗衣機 | 2 | 雷雨 | 4 |
| 水滴 | 5 | 鍵盤打字 | 4 |
| 警報器 | 4 | 合計 | **60** |

## 查重及剩餘風險

[選樣程式](sources_select.py)沿用 [R11 的歷史比對](../round11/sources_README.md)，加上 R11 的語音、環境聲、混音輸入、歌曲、現場及安靜對照清單。歷史比對涵蓋 R8 的歷史索引、R8 fresh、R9、R10 開發與測試清單，以及粵語和普通話兩份 FLEURS test 壓縮檔內的 1,764 個 WAV。最終 120 個來源在可核對的欄位中均未發現相同來源 ID、檔名或音訊雜湊。比對包括原檔、WAV 音訊資料、48 kHz 單聲道、中央 5 秒，以及去直流後兩種音量規格的雙聲道片段。

**不同來源 ID 仍可能包含同一段音訊。** 初選雷雨錄音 `1-23222-A-19.wav` 與 R10 的 `1-24524-C-19.wav` 相差約 1.018 秒，對齊後約 3.98 秒的重疊波形絕對相關係數達 0.975。已排除原始來源 23222 的所有片段，將第 45 段背景換為排序中的下一段合格雷雨錄音 `1-115521-A-19.wav`，其餘位置不變。

[波形複核程式](sources_overlap.py)以 R8 fresh 至 R11 清單的 186 段 ESC 背景作歷史對照。加上本輪內部互比，共 12,930 對。對單聲道 PCM 取每 36 個樣本的平均，於 1,225 Hz 檢查前後最多 3 秒的時間偏移，每次重疊至少 2 秒，計算重疊部分的 Pearson 相關係數絕對值。再於 11,025 Hz 複核同作者或初篩係數達 0.4 的配對。最終清單共有 193 對進入複核，最高係數為 0.477，其中 182 對同作者的最高值為 0.222，均未觸發 0.90 的人工覆核門檻。這是尋找波形重疊的篩查，無法排除變速、不同角度、短於兩秒或其他改編。

- 本輪 60 個朗讀題號互異，排除了歷史同語言題號及可核對的相同正規化文本。全部題號都曾有其他語言的譯文，故 `prior_translation` 均為 1。無法保證講者或題材全新，也沒有外部模型的完整訓練清單。
- 環境聲有 46 位上傳者，其中 18 位曾出現在 R10 或 R11，共佔本輪 32 段。dobroide 佔 9 段，包含全部飛蟲及洗衣機錄音。兩段洗衣機的標題日期相同，可能是同次錄音的不同階段。4 段雷雨均出自 csengeri。這些類別的表現易受特定作者、設備或場景影響。
- 依類別和題名排除明示含人群或對話的背景，未逐段人工聽審，仍可能混有遠處人聲。若要據此決定是否發佈，建議同時核對誤報個案及同作者的集中程度。

## 署名及使用條件

- Google FLEURS（Conneau 等人）[原始資料](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data)採 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- Karol J. Piczak 的 [ESC-50 資料包](https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip)及[署名表](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE)列出每段來源。上游 Freesound 標記為 CC-BY 的有 39 段，CC0 有 21 段。本輪使用的 60 段 ESC-50 資料集片段均按 [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) 作非商業評測。清單逐段保留原作者、標題、來源網址及兩層授權。原始 WAV 僅留在本機評測目錄。

## 重建

從專案根目錄執行下列命令，將目錄換成存有壓縮檔的位置。本輪使用 Python 3.14.3、NumPy 2.4.2 及 FFmpeg 8.0.1。其他重採樣實作可能產生不同的衍生雜湊。

```sh
python3 -m benchmarks.round12.sources_select "/path/to/archives"
python3 -m benchmarks.round12.sources_overlap "/path/to/archives"
```

目錄須有三語 dev TSV 及 tar.gz、粵語與普通話 test TSV 及 tar.gz、ESC-50 ZIP。程式以 SHA-256 辨識壓縮檔和索引，預設使用 `results/round8-fresh/audit/historical_keys.csv`。原始 WAV 及各自的 `manifest.csv` 寫入 `results/round12/speech/` 及 `results/round12/noise/`。重新執行時會按位元組查驗現有檔案，遇到差異即停止。
