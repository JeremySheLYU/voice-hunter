# Voice Hunter R12 低電平試聽

[播放 33 秒試聽](Voice-Hunter-R12-demo.mp3) · [重建程式](demo.py) · [朗讀來源清單](sources_speech.csv)

每組依次播放 **混音、R12 提取的人聲、原始朗讀**，各 5 秒。第一組可聽風噪起伏時的字尾，第二組可比較低頻嗡鳴消退後還剩哪些雜音。R11 對這兩組均拒絕輸出，因此沒有 R11 音軌。

| 場景 | 混音開始 | R12 開始 | 原聲開始 | 混音 RMS | SI-SDR 提升 | 輸出 SI-SDR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 粵語女聲與合成風噪 | 0:00 | 0:05.5 | 0:11 | −57.10 dBFS | +12.13 dB | +5.86 dB |
| 普通話男聲與合成嗡鳴 | 0:17 | 0:22.5 | 0:28 | −57.75 dBFS | +20.12 dB | +8.20 dB |

**這兩組是特意挑選的示範，未計入評測統計。** 兩段朗讀取自本輪評測庫，以另行合成的背景製作 14 組候選混音。初選時跳過 1 組會呼叫 HTDemucs 的輸入，從其餘候選選出兩組 R11 拒絕而 R12 提升較明顯的例子。成品由凍結版本的正常推論流程重新產生，兩組均走 `environment-vad`。這些數值僅描述兩段示範，無法推論普遍改善幅度或現場聽感。

## 混音與回放

- 人聲及背景先各自調至 RMS 0.05。第一組人聲比風噪低 6 dB，第二組比嗡鳴低 12 dB。兩組混音及相應的參考朗讀均再衰減 32 dB。背景以固定種子 1217 生成，分別為隨時間起伏的濾波噪聲，以及 60 Hz 基音、諧波和少量濾波噪聲。
- 以單聲道訊號複製到左右兩聲道，在 48 kHz 下進行推論。表中指標取自回放調整及 MP3 編碼之前。為方便聆聽，六段各自調整增益並加上 10 毫秒淡入淡出。播放音量無法反映模型輸入或輸出電平。
- 段間留半秒，組間留一秒。以 192 kbps MP3 輸出後重新解碼，核對了六段的波形、總長和峰值。

## 來源與署名

Google FLEURS（Conneau 等人），[資料集](https://huggingface.co/datasets/google/fleurs)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。兩段均取中央 5 秒，經重採樣、混音、語音提取、音量調整及編碼。所有背景皆由程式合成，未使用 ESC-50 等限制非商業用途的錄音。

- 0:00 的[粵語錄音](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/yue_hant_hk/audio)為 `dev/2994905822188465985.wav`。
- 0:17 的[普通話錄音](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/audio)為 `dev/635257638264844838.wav`。

從專案根目錄執行以下命令，預設讀取 `results/round12/speech/`，輸出檔需使用新名稱。

```sh
python3 -m benchmarks.round12.demo --out Voice-Hunter-R12-demo.mp3
```
