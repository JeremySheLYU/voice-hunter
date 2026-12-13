# Voice Hunter R9 實測報告

2026 年 12 月 12 日 · [84 秒試聽](Voice-Hunter-R9-demo.mp3) · [新錄音逐段結果](main.csv) · [舊案例回歸](regression.csv) · [完整統計](summary.json)

**新測的 60 組說話聲混音中，R9 有 58 組達到 +3 dB，比 R8 多兩組。** 新增的兩組都是吉他伴奏。R9 在兩組環境聲上仍有負提升。歌聲另用既有的 `singing-vocals` 模式評估，官方測試歌曲有 47/50 首達標。

## 先聽差別

每組共 16 秒。先聽原混音 5 秒，停半秒後聽提取結果 5 秒，再停半秒後聽乾淨參考人聲 5 秒。各段獨立調整播放音量及淡入淡出。數值在播放處理和 MP3 編碼前計算。

| 起點 | 聲音 | 提取模式 | SI-SDR 提升 |
| --- | --- | --- | ---: |
| 0:00 | 粵語與雙簧管 | R9 說話聲 | +22.38 dB |
| 0:17 | 英語與小號 | R9 說話聲 | +10.86 dB |
| 0:34 | 粵語與長號，退步案例 | R9 說話聲 | +1.42 dB |
| 0:51 | 男聲氣聲練習與吉他 | HTDemucs 歌聲 | +16.25 dB |
| 1:08 | 女聲顫音練習與吉他 | HTDemucs 歌聲 | +23.94 dB |

## R9 改了哪一步

在工作台選「說話聲 · 分軌後複核（R9 實驗）」，或使用 `--mode speech-verified`。R7、R8 和獨立歌聲模式可以繼續使用。R9 沿用既有模型與權重，沒有重新訓練。

左右聲道近乎相同時，R9 用原有的音樂分類器判斷有無伴奏。判定有伴奏時，即使初次語音分數很低，也先用 HTDemucs 取得候選人聲。環境聲仍走 DeepFilterNet3。強音樂和弱音樂都可能啟動較耗時的 HTDemucs，包含純樂器錄音。

- 音樂路徑和低信心語音均檢查候選軌能量與語音分數。候選能量須達原混音的 1%。
- 原語音分數低於 0.5 時，分軌後的語音判別分數和 YAMNet 語音類別分數都須達 0.5。這兩個訊號來自同一個編碼器，彼此相關。判別分數沒有校準為機率。
- 如果音樂判斷接近邊界，原混音初步通過語音判斷但信心較低，且 HTDemucs 複核失敗，會再試一次環境降噪並複核。這保留了時鐘滴答聲下的普通話。環境聲初判未通過時，沿用 R8 的原始與增強分數平均門檻。
- 具有明顯空間差異的雙聲道輸入仍使用原有路徑。本輪沒有測量空間定位或實時延遲。

## 新錄音對比

| 方法 | 偵測正確率 | F1 | 環境聲 | 管樂 | 吉他 | 總達標率 | 提升中位數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R8 | 119/120（99.17%） | 0.9916 | 13/15 | 15/15 | 28/30 | 56/60（93.33%） | +11.28 dB |
| **R9** | **120/120（100%）** | **1.0000** | **13/15** | **15/15** | **30/30** | **58/60（96.67%）** | **+12.06 dB** |
| DeepFilterNet3 | — | — | 13/15 | 13/15 | 21/30 | 47/60（78.33%） | +8.16 dB |
| HTDemucs v4 | — | — | 8/15 | 15/15 | 30/30 | 53/60（88.33%） | +11.91 dB |

R9 把 15 段有說話聲的環境混音都送往 DeepFilterNet3，45 段有說話聲的器樂混音都送往 HTDemucs。這批錄音的優勢來自分流和人聲確認。兩個直接模型沒有相同的拒絕機制，只比較分軌。每個輸入的相同模型運算可共用一次估計，管線分別取得副本，沒有向模型提供參考音或標籤。

- R9 保留了 R8 所有達標案例。兩者都有輸出的 59 組中，3 組提升超過 0.0001 dB，56 組在容差內，逐段差值中位數是 0 dB。
- 新增達標的粵語配吉他由 +1.07 升至 +7.41 dB。英語配爵士吉他由拒絕輸出變成 +12.17 dB。兩段未達標的英語混音分別是雨聲（−0.76 dB）和狗叫（−0.60 dB），兩段原本的人聲都比背景高 6 dB。
- R9 的粵語、普通話、英語依次為 20/20、20/20、18/20。每組樣本很小，無法據此判斷語言差異。60 個純背景沒有誤報，也不足以證明實際誤報率為零。

## 上輪四個錯例

[上輪的 120 個輸入](../round8/fresh/inputs.csv) 已參與問題分析，這裡只用來檢查改動。R8 使用原始逐段結果，R9 重新推論，逐一比對原始輸入及參考音雜湊。

| 案例 | R8 | R9 |
| --- | --- | --- |
| 英語配小號，−6 dB | 漏判 | +10.86 dB |
| 粵語配雙簧管，−6 dB | 漏判 | +22.38 dB |
| 上低音薩克斯風獨奏 | 誤報 | 正確拒絕 |
| 長號獨奏 | 誤報 | 正確拒絕 |

舊批次的偵測由 116/120 增至 120/120，分軌由 50/60 增至 52/60。普通話配法國號也從 +0.86 升至 +4.46 dB。另有一段粵語配長號從 +4.20 降到 +1.42 dB，這是試聽中的第三組。兩批各自比較，勿把舊批次的 83.33% 和新批次的 96.67% 相減當作版本效果。

## 人聲比背景低 12 dB

[壓力測試](stress.csv) 重混主測裡的 15 組環境聲與 15 組管樂。這 30 組全有人聲，不增加獨立錄音數，只能測召回和分軌。

| 方法 | 環境聲 | 管樂 | 合計 | 漏判 |
| --- | ---: | ---: | ---: | ---: |
| R8 | 11/15 | 13/15 | 24/30 | 6 |
| R9 | 11/15 | 15/15 | 26/30 | 4 |
| DeepFilterNet3 | 14/15 | 13/15 | 27/30 | — |
| HTDemucs v4 | 7/15 | 15/15 | 22/30 | — |

R9 找回雙簧管下的英語（+22.99 dB）和單簧管下的粵語（+25.13 dB）。剩下四段漏判在雨聲兩段、柴火和海浪各一段。直接使用 DeepFilterNet3，柴火、海浪及一段雨聲可分別提升 +13.21、+3.76、+6.32 dB，另一段雨聲則為 −8.74 dB。

**下一輪優先檢查降噪後的語音拒絕條件。** 可在獨立開發集加入短時語音證據，並保留純雨聲、柴火、海浪及管樂對照，檢查增加召回時會不會同時增加誤報。還需另做麥克風同步收音、長錄音和盲聽驗證。

## 歌聲與音樂

說話聲模式不適合衡量持續歌唱。本輪用既有 HTDemucs v4 歌聲模式，以獨立歌聲為參考。以下結果用來定位歌聲模式的限制，無法歸因於 R9 的語音複核。

| 組別 | 達標數 | 達標率 | 提升中位數 |
| --- | ---: | ---: | ---: |
| [MUSDB18 官方測試曲](songs.csv)，原混音 | 47/50 | 94.00% | +12.65 dB |
| [MUSDB18 額外曲風](vocals_manifest.csv)，官方訓練曲 | 10/10 | 100% | +12.21 dB |
| [VocalSet 清唱配吉他](techniques.csv)，受控混音 | 60/60 | 100% | +16.46 dB |

官方測試曲中，流行搖滾 35/36、重金屬 4/4、電子音樂 2/4、饒舌 3/3、雷鬼 2/2、搖滾 1/1。未達標的是 Motor Tapes 的 *Shore*（−26.51 dB）、PR 的 *Happy Daze*（−4.26 dB）和 Skelpolu 的 *Resurrection*（−2.19 dB）。僅有四首電子音樂，不能由此概括整個曲風。補充的鄉村、爵士、流行、創作歌手類曲目來自官方訓練集，預訓練模型可能接觸過。所用的 SiSEC 音訊已由發佈方選取活躍片段，每曲只評測中間五秒。[歌曲分軌、版權及勘誤說明](vocals_protocol.md)

VocalSet 選用 8 位歌手的 60 段練聲，涵蓋強聲、氣聲、顫音、唇顫音、氣泡音等 12 種技巧，每種 5 段。30 段吉他各用兩次，與說話聲主測共用。三檔信噪比各 20 組，各唱法的信噪比分布不同。這些練聲沒有完整歌詞或複雜編曲，無法代表整首歌曲。[清唱篩選方法](singing_protocol.md)

本輪另外下載 [LibriVox 2006](https://librivox.org/christmas-carol-collection-2006/) 和 [2009](https://librivox.org/christmas-carol-collection-2009/) 兩輯共 42 段錄音，約 119 分鐘。目錄標示英語 38、拉丁語 3、西班牙語 1。每段中央五秒都完成分軌，兩軌相加與輸入的最大樣本誤差為 5.96 × 10⁻⁸。沒有獨立人聲參考，只檢查文件可處理性及重建。軌道可相加無法證明歌聲分離乾淨。[目錄](extra_sources.csv) · [處理紀錄](extra.csv)

## 來源、切分與評測方法

[查重清單](source_checks.csv) 共 318 筆。當中的 36 筆（18 段語音、9 段環境聲、9 段管樂）只用於開發。其餘 282 筆包含下列來源。多數錄音從已下載的原始資料包重新選取。試聽用到的 R8 舊素材另計。

| 新選素材 | 數量 | 用途 |
| --- | ---: | --- |
| [FLEURS](speech_sources.csv) | 60 | 粵語、普通話、美式英語各 20 段，各 10 女聲和 10 男聲標籤，60 個不同提示句編號 |
| [ESC-10](noise_sources.csv) | 15 | 環境背景和配對對照 |
| [ChoraleBricks](wind_sources.csv) | 15 | 管樂實錄和配對對照 |
| [GuitarSet](music_sources.csv) | 30 | 六名樂手、五種風格，吉他獨奏與伴奏各 15 段 |
| [VocalSet](singing_sources.csv) | 60 | 五個母音及十二種唱法 |
| [MUSDB18](vocals_manifest.csv) | 60 | 有獨立歌聲參考的原混音 |
| [LibriVox](extra_sources.csv) | 42 | 無參考的歌唱錄音 |

依可用的檔案 SHA-256、錄音 ID、解碼或選段雜湊和 FLEURS 提示句，比對本輪、R8 及歷史索引，未發現已測錄音重複。30 筆吉他檔案出現在早期全目錄，已另排除實際測試過的 84 筆及同一樂手與曲譜的另一版本。無法排除未記錄的轉碼、同一樂手或歌手、相同作品與外部模型訓練資料重疊。

每段取中央五秒，以 FFmpeg 解碼為 48 kHz。受控混音去直流、按均方根調整電平、以共同增益保護峰值，並將單聲道複製成雙聲道。主測按來源 SHA-256 排序及預定規則配對，−6、0、+6 dB 各 20 組。60 段說話各用一次，每段背景另作一個無添加語音的對照。所以 120 個判斷共用 60 組背景。這些對照以來源類別為依據，沒有逐幀人工標記。原版歌曲保留立體聲與原始相對音量。

輸出說話軌即算判定有人說話。相對原混音，與參考聲軌的雙聲道 SI-SDR 提升至少 3 dB 算達標。正例若被拒絕，算漏判且未達標。提升中位數僅取有輸出的正例。新語音主測與壓力測試均先鎖定[主測輸入](main-inputs.csv)和[壓力輸入](stress-inputs.csv)，再執行推論。[程式及模型校驗碼](frozen.sha256)

## 試聽檔署名

試聽檔由下列 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 來源剪輯，經過混音、分軌、音量匹配、淡入淡出及 MP3 編碼。其他原始資料及模型沿用各自條款。MUSDB18 素材僅用於研究，沒有收入試聽檔。

- 0:00、0:17、0:34 使用 Google FLEURS（Conneau 等）和 Stefan Balke、Axel Berndt、Meinard Müller 的 [ChoraleBricks](https://zenodo.org/records/15463260)，演奏者依次為 performer_08、performer_01、performer_03。對應上輪 music-25、03、10 的語音混音。[音源對照](../round8/fresh/inputs.csv)與[逐筆來源](../round8/fresh/sources.csv)。
- 0:51、1:08 使用 Julia Wilkins、Prem Seetharaman、Alison Wahl、Bryan Pardo 的 [VocalSet](https://zenodo.org/records/1442513) 和 Qingyang Xi、Rachel M. Bittner、Johan Pauwels、Xuzhou Ye、Juan P. Bello 的 [GuitarSet](https://zenodo.org/records/3371780)。對應 vocalset-01 和 vocalset-04，音源 ID 見[逐段清單](techniques.csv)。

## 重跑

在專案根目錄使用已配置兩個模型的 Python 環境。[安裝指引](../../docs/usage.md#extract-speech-in-noise-or-over-music) · 本輪使用 Python 3.14.3、NumPy 2.5.5、ONNX Runtime 1.32.0、FFmpeg 8.0.1。換用解碼器版本可能改變輸入雜湊。下列輸出需使用新檔名。

```sh
python -m benchmarks.round9.regression --out results/replay-r9.csv
python -m benchmarks.round9.evaluate --lock benchmarks/round9/main-inputs.csv --out results/replay-main.csv
python -m benchmarks.round9.evaluate --stress --lock benchmarks/round9/stress-inputs.csv --out results/replay-stress.csv
python -m benchmarks.round9.song_eval songs --out results/replay-songs.csv
python -m benchmarks.round9.song_eval techniques --out results/replay-techniques.csv
python -m benchmarks.round9.extra_eval --out results/replay-extra.csv
python -m benchmarks.round9.summarize
python -m benchmarks.round9.audit --out results/replay-audit.csv
python -m unittest discover -s tests -p 'test_*.py'
```

`summarize` 讀取本目錄已保存的逐段 CSV，重新核對輸入雜湊及達標計數。`audit` 另需上輪本機歷史索引。原始音訊快取位於 `results/round9/` 和 `results/round8-fresh/`，不隨 Git 發佈。需要還原時，請按清單中的 URL 取得相應資料包。

- [restore.py](restore.py) 讀取三個 FLEURS 開發集壓縮檔（名稱以 dev 開頭）、ChoraleBricks 與 ESC-50 原始 ZIP。使用 `python -m benchmarks.round9.restore ~/Downloads`，加上 `--verify-only` 可只核對原始成員。
- [music_sources.py](music_sources.py) 使用 `python -m benchmarks.round9.music_sources ~/Downloads/audio_mono-mic.zip`。歌曲和清唱的重建方式見上文兩份資料說明。本機以臨時解碼器讀取 VocalSet 分片並驗證 WAV，持久腳本的可選 PyArrow 重建路徑未在此環境實測。
- [extra_sources.py](extra_sources.py) 讀取兩個 LibriVox ZIP。試聽檔可用 `python -m benchmarks.round9.listen --out results/replay-listen` 後接 `python -m benchmarks.round9.reel results/replay-listen --out results/replay-demo.mp3` 重建。
