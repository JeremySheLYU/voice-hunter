# Singing extraction on new Cowboy Collective songs

Owen Earl wrote and performed the vocals on *Songs of the Cowboy (Vol. 01)*. We used the first three numbered songs in his published stem collection. These songs and this singer are new to Voice Hunter's evaluation. All three recordings feature the same singer. The externally pretrained models' training overlap is unknown. The artist credits the recordings to the Cowboy Collective under CC BY 4.0. [Artist credits and license](https://cowboycollective.bandcamp.com/album/songs-of-the-cowboy-vol-01-remix-stems) · [Original files](https://github.com/CowboyCollective/CowboySongs-01/tree/fa9b14da6efa9f64702a3d5f7ffab1eaa9733996/Stems)

| Five-second excerpts | Speech mode ≥3 dB | Singing mode ≥3 dB | Median singing improvement |
| --- | ---: | ---: | ---: |
| Cowboy Man | 1/3 | 3/3 | +10.02 dB |
| I'm a Cowboy | 1/3 | 3/3 | +9.35 dB |
| Cowboy Jail | 0/3 | 0/3 | +1.97 dB |
| All three songs | 2/9 | 6/9 | +8.92 dB |

The speech mode returned eight excerpts, and the singing mode returned nine. The singing mode improved on the speech estimate in all eight paired returns, by a median of 5.74 dB. All three missed singing-mode thresholds were from *Cowboy Jail*. [Per-excerpt results](measured/cases.csv) · [Summary by song](measured/summary.json)

### Test protocol

Before scoring we selected the artist's instrumental and processed main-vocal stems for each song. Decode them to 48 kHz stereo, sum at the exported relative levels, and apply the same peak protection to the mixture and target. This controlled mix measures recovery of a known lead vocal, including its effects. Additional standalone backing-vocal stems and master-bus processing are outside this test.

Divide a grid of consecutive five-second windows into thirds. Within each third use the window with the highest mean square energy of the vocal reference and verify that the accompaniment is active. The time-selection rule uses the source tracks and does not depend on either algorithm's results. Both modes receive the same mixture without timing or reference information. The old speech mode can decline. A useful return improves stereo SI-SDR at least 3 dB over the input. All nine requests enter the denominator. Medians cover returned audio only.

### Reproduce

The [source manifest](sources.json) records the pinned Git revision, original paths, Git blob IDs and SHA-256 checksums. The results directory holds measurements only. Install the speech and singing models described in the project instructions. Run from the repository root:

```sh
python -m benchmarks.singing.heldout.evaluate \
  --cache results/singing-cowboy-sources --fetch --out results/singing-cowboy
```
