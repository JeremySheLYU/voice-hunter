# R10 朗讀與環境聲素材

2026 年 12 月 12 日，共 144 個原始單聲道 WAV，合計 81,099,504 位元組。從本機已有的資料集壓縮檔重新選取，保留原檔位元組。選取與查重不執行人聲模型。下列數字僅統計這兩類素材。

| 用途 | 朗讀 | 環境聲 |
| --- | --- | --- |
| 開發 | [12 段](sources_devspeech.csv)，每語言男女各 2 段 | [12 段](sources_devnoise.csv)，7 類 |
| 評測 | [60 段](sources_speech.csv)，每語言男女各 10 段 | [60 段](sources_noise.csv)，9 類 |

朗讀涵蓋粵語、普通話和英語。性別依資料集欄位統計。原始取樣率為 16 kHz，計算時以 48 kHz 解碼並核對中央 5 秒。環境錄音為 44.1 kHz、每段 5 秒。評測有引擎 11 段，昆蟲、吸塵機、洗衣機各 9 段，水滴 8 段，鳥鳴 7 段，雷雨 5 段，狗叫和火焰聲各 1 段。依類別和原始標題排除明示含人聲的錄音，未逐段人工聽審，不能排除偶發的背景人聲。純雨聲和海浪在排除歷史同源錄音後沒有剩餘樣本。

## 查重範圍

- 比對 R8 歷史索引、R8 fresh 清單和輸入、R9 各組來源與測試清單，另比對粵語及普通話 FLEURS test 壓縮檔內 1,764 個 WAV 的檔名、原始檔與 PCM 雜湊。
- 本批 144 個檔案的來源 ID、檔名、檔案 SHA-256、WAV data 區塊、48 kHz 單聲道、中央 5 秒及前輪規格的去直流雙聲道片段雜湊均無重複。環境錄音來自 72 個不同 Freesound 帳號，每個原始錄音 ID 至多抽取一個切段。
- 朗讀排除歷史同語言題號及可查得的相同正規化文本。本輪開發和評測合計 72 個不同題號。因三語共用題庫，評測 48/60、開發 12/12 的題號曾在早期版本以其他語言出現，已標為 `prior_translation=1`。餘下 12 個未見題號皆屬粵語，不能用這些樣本獨立推論語言效果。
- 此查重可識別相同來源與相同內容的精確雜湊。錄音者、說話者或場景仍可能與舊資料重合，也未排除所有轉碼、重新切段、翻譯和模型預訓練資料的關聯。

## 來源與使用範圍

- Google FLEURS（Conneau 等人）的 [dev 原始資料](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data) 採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。`split` 表示上游集合，`usage` 表示本輪用途。
- Karol J. Piczak 的 [ESC-50 壓縮檔](https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip) 和 [逐段署名](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) 列出兩種資料集授權。本批 70 段依 [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) 限於非商業用途，狗叫和火焰聲兩段屬 ESC-10，採用 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。每段原作者、Freesound 網址、上游原始授權和資料集授權分開列於清單。

## 重現選樣

從專案根目錄執行。需要 Python 3.11 以上、NumPy 及 ffmpeg。此次使用 Python 3.14.3、NumPy 2.4.2、ffmpeg 8.0.1。解碼器或浮點運算環境變更時，部分重採樣衍生雜湊可能不同。

```sh
python3 benchmarks/round10/sources_select.py "$HOME/Downloads" --check-test-archives
```

將三個語言的 dev TSV 與壓縮檔、粵語與普通話的 test TSV 和壓縮檔、ESC-50 ZIP 放入參數指定資料夾。支援瀏覽器的同名下載編號，如 `dev (1).tar.gz`。程式按 SHA-256 辨識 FLEURS 檔案與核對 ESC-50 版本，歷史索引預設在 `results/round8-fresh/audit/historical_keys.csv`。已有檔案時會驗證相符，不會覆寫不同內容。四組原始音檔分別存於 `results/round10` 對應的 `usage` 目錄。
