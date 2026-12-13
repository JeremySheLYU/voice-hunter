# R10 弱人聲試聽與錄音署名

[播放 50 秒試聽](Voice-Hunter-R10-demo.mp3) · [R9 原測試紀錄](../round9/stress.csv) · [重建程式](demo.py)

三組均來自 R9 的 −12 dB 壓力測試。人聲在混音時比環境聲低 12 dB，R9 對這三組都沒有輸出。這些是用於開發的指定案例，不能用它們估算對新錄音的成功率。

每組依次播放原混音、R10 提取結果、乾淨說話聲，每段 5 秒，段間停 0.5 秒，組間停 1 秒。建議留意海浪掩蓋下的字尾，以及雨聲中是否仍有說話聲被削弱。

| 原混音 | R10 | 參考 | 場景與案例 | SI-SDR 提升 | 說話聲片段 | 環境聲原作及作者 |
| --- | --- | --- | --- | ---: | --- | --- |
| 0:00 | 0:05.5 | 0:11 | 普通話與柴火聲 · noise-08-stress | +13.43 dB | [cmn_hans_cn](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/audio) · 11968496623114323568 | [FireBurning_v2.wav](https://freesound.org/people/pcaeldries/sounds/30322/) · pcaeldries |
| 0:17 | 0:22.5 | 0:28 | 粵語與海浪聲 · noise-10-stress | +8.50 dB | [yue_hant_hk](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/yue_hant_hk/audio) · 6460207770704484552 | [20100803.surf.seagulls.wav](https://freesound.org/people/dobroide/sounds/102852/) · dobroide |
| 0:34 | 0:39.5 | 0:45 | 英語與雨聲 · noise-15-stress | +6.85 dB | [en_us](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/en_us/audio) · 16685771406658302555 | [rain.wav](https://freesound.org/people/schafferdavid/sounds/198321/) · schafferdavid |

[Google FLEURS](https://huggingface.co/datasets/google/fleurs)（Conneau 等）說話聲採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。環境聲取自 Karol J. Piczak 整理的 [ESC-10](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6)，該子集採用 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。前兩段 Freesound 原錄音標為 CC BY，第三段原錄音標為 [CC0](https://creativecommons.org/publicdomain/zero/1.0/)。各段原始下載網址、檔案及雜湊均可在[說話聲清單](../round9/speech_sources.csv)與[環境聲清單](../round9/noise_sources.csv)中查閱。

試聽檔經過剪輯、重採樣、混音、分軌、逐段播放音量調整、淡入淡出及 MP3 編碼。播放音量以均方根 0.065 為目標，峰值上限為 0.9。柴火聲瞬間峰值高，第一段原混音聽起來會比較小聲。分軌指標以播放處理前的波形計算。

在專案根目錄保留 R9 的原始語音和環境聲快取後，可使用下列命令重建。

```sh
python -m benchmarks.round10.demo --out results/replay-r10-demo.mp3
```
