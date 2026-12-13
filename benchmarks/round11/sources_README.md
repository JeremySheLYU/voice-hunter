# R11 朗讀與環境聲素材

2026 年 12 月 12 日，自已下載的公開資料集壓縮檔另選 120 個單聲道 WAV，共 66,462,280 位元組。這一批供評測使用。選樣依來源、標籤、檔案雜湊及長度進行，未執行人聲偵測或分軌。每段取中央 5 秒供後續混音與對照。

## 評測組成

- [朗讀清單](sources_speech.csv) 包含粵語、普通話、英語各 20 段。各語言依資料集標籤取女聲和男聲各 10 段，原始取樣率 16 kHz。上游 FLEURS 將這些錄音歸在 dev，清單的 `usage` 欄記錄本輪用途。
- [背景清單](sources_noise.csv) 包含 60 個 Freesound 原錄音 ID，每位上傳者在本輪各有一段。每段長 5 秒，取樣率 44.1 kHz。R10 的誤報集中在飛蟲及洗衣機，因此 R11 刻意增加這些背景的比重。新舊批次的整體分數無法直接比較。

| 類別 | 數量 | 類別 | 數量 |
| --- | ---: | --- | ---: |
| 飛蟲 | 10 | 洗衣機 | 10 |
| 引擎 | 7 | 吸塵機 | 8 |
| 蟋蟀 | 5 | 手鋸 | 5 |
| 雷雨 | 3 | 鍵盤打字 | 4 |
| 水滴 | 4 | 飛機 | 4 |

飛蟲和蟋蟀保留 ESC-50 的獨立分類。依資料集類別與原始標題排除明示含對話或人群的錄音，未逐段人工聽審，仍可能混有遠處人聲或其他環境聲。

## 查重範圍

沿用 [R10 的歷史比對](../round10/sources_README.md)，涵蓋 R8 歷史索引、R8 fresh、R9 的開發與測試清單，以及粵語、普通話兩份 FLEURS test 壓縮檔內的 1,764 個 WAV。本輪另納入 R10 開發和評測的語音與環境聲清單、混音輸入、額外歌曲和唱法測試。

- 在可取得的歷史欄位中，未發現相同來源 ID、檔名、原檔 SHA-256、WAV 音訊資料、48 kHz 單聲道或中央 5 秒片段雜湊。另核對去直流後兩種音量規格的雙聲道雜湊。相同 Freesound ID 即使切段不同也會排除。
- 朗讀排除歷史同語言題號及可核對的相同正規化文本。本輪 60 個題號互不重複，但每一題都在先前批次以其他語言出現，故 `prior_translation` 全部為 1。這批資料可檢驗未測錄音上的表現，無法據此推論新題材的效果。
- 60 位環境錄音上傳者中有 28 位曾出現在 R10。未排除相同說話者、相同錄音場景、重新轉碼或外部模型曾用的素材。應以相同混音逐段對比版本。

## 來源與使用範圍

- Google FLEURS（Conneau 等人）的 [dev 原始資料](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data) 採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- Karol J. Piczak 的 [ESC-50 資料包](https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip)及[逐段署名](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE)列有各段來源。本批 60 段全部按 [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) 限於非商業研究。原作者、原始標題、網址、Freesound 上游授權及資料集授權分列於清單。原始 WAV 留在本機評測快取。

## 重建與核對

[選樣程式](sources_select.py) 使用 Python 3.11 以上、NumPy 和 FFmpeg，並匯入 R10 的雜湊、解碼和歷史核對函式。本輪重建環境為 Python 3.14.3、NumPy 2.4.2、FFmpeg 8.0.1。不同的重採樣實作可能改變衍生雜湊。

從專案根目錄執行，將最後一個參數改為包含所有壓縮檔的目錄。

```sh
python3 -m benchmarks.round11.sources_select "/path/to/archives"
```

目錄須含三語 dev TSV 及 tar.gz、粵語與普通話 test TSV 及 tar.gz、ESC-50 ZIP。支援同名下載編號，依 SHA-256 辨識。歷史索引預設在 `results/round8-fresh/audit/historical_keys.csv`。原檔寫入 `results/round11/speech/` 及 `results/round11/noise/`。重跑會驗證現有檔案與清單的位元組是否一致，遇到差異即停止。本批已完整重建兩次，逐筆核對結果一致。
