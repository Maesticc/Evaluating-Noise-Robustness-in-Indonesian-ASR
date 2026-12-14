# User testing results (Whisper, 5 participants x 3 tasks)

T1 = quiet room, T2 = noisy room, T3 = free reading. WER/CER are corpus-level (total errors / total reference words or characters) with the experiments' text normalization. Latencies are medians of the per-session p50 values (ms). Take selection: `session_selection.csv`.

## By task

| task | sessions | ref_words | wer | cer | first_partial_ms | update_ms | final_latency_ms | rtf |
|---|---|---|---|---|---|---|---|---|
| T1 | 5 | 141 | 14.2 | 7.1 | 1531 | 895 | 1930 | 0.173 |
| T2 | 5 | 156 | 28.2 | 13.9 | 1620 | 901 | 2156 | 0.182 |
| T3 | 5 | 149 | 29.5 | 15.3 | 1492 | 996 | 2063 | 0.207 |
| all | 15 | 446 | 24.2 | 12.3 | 1531 | 901 | 2020 | 0.187 |

## Questionnaire (scale 1-5, n = 5)

| question | mean | min | max |
|---|---|---|---|
| Kemudahan penggunaan | 4.4 | 3 | 5 |
| Kecepatan (responsiveness) | 4.6 | 4 | 5 |
| Kualitas transkripsi | 4.2 | 4 | 5 |
| Kepuasan keseluruhan | 4.6 | 4 | 5 |

Would use the app: Mungkin 3, Ya 1, Tidak 1

## Feedback

| participant | feedback |
|---|---|
| P01 | Tidak ada sudah cukup baik, tapi coba tingkatin kualitas nya |
| P02 | Tambahin fitur hapus bisa lebi dari 1 jangan cuma apus semaua, sisanya ok |
| P03 | ga ada |
| P04 | Evaluasi kalo udh dpt hasil bs disimpen juga |
| P05 | jadiin app dong bisa di hp buat bantu |

## By participant

| participant | sessions | ref_words | wer | cer | first_partial_ms | update_ms | final_latency_ms | rtf | Kemudahan penggunaan | Kecepatan (responsiveness) | Kualitas transkripsi | Kepuasan keseluruhan | would_use |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | 3 | 97 | 23.7 | 15.7 | 1528 | 1372 | 2020 | 0.259 | 5 | 4 | 4 | 5 | Mungkin |
| P02 | 3 | 89 | 27 | 11.1 | 1575 | 1088 | 2164 | 0.203 | 4 | 4 | 4 | 4 | Ya |
| P03 | 3 | 88 | 12.5 | 4.8 | 1531 | 872 | 2102 | 0.162 | 3 | 5 | 4 | 4 | Tidak |
| P04 | 3 | 88 | 25 | 15.2 | 924 | 864 | 1547 | 0.146 | 5 | 5 | 5 | 5 | Mungkin |
| P05 | 3 | 84 | 33.3 | 14 | 1611 | 895 | 2063 | 0.167 | 5 | 5 | 4 | 5 | Mungkin |

## Per session

| participant | task | wer | cer | substitutions | deletions | insertions | ref_words | audio_sec | first_partial_ms | update_ms | final_latency_ms | rtf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | T1 | 31.25 | 25.64 | 3 | 0 | 7 | 32 | 16.98 | 1100.2 | 1371.8 | 1972.8 | 0.242 |
| P01 | T2 | 21.21 | 8.37 | 6 | 0 | 1 | 33 | 20.79 | 1797.3 | 1171.5 | 2878.4 | 0.229 |
| P01 | T3 | 18.75 | 14.21 | 3 | 0 | 3 | 32 | 15.39 | 1528 | 1653.7 | 2020 | 0.306 |
| P02 | T1 | 17.86 | 3.28 | 4 | 0 | 1 | 28 | 13.89 | 1575.2 | 1089.9 | 2294.7 | 0.183 |
| P02 | T2 | 48.39 | 23.96 | 9 | 2 | 4 | 31 | 15.9 | 1620.1 | 901.4 | 1783.2 | 0.2 |
| P02 | T3 | 13.33 | 4.37 | 4 | 0 | 0 | 30 | 12.3 | 1491.6 | 1087.7 | 2164 | 0.226 |
| P03 | T1 | 3.45 | 0.54 | 1 | 0 | 0 | 29 | 14.4 | 1531 | 799 | 1695.1 | 0.14 |
| P03 | T2 | 6.45 | 2.03 | 2 | 0 | 0 | 31 | 23.7 | 1621.8 | 1058.3 | 2567.8 | 0.184 |
| P03 | T3 | 28.57 | 11.96 | 5 | 0 | 3 | 28 | 14.58 | 1346 | 872.4 | 2101.7 | 0.162 |
| P04 | T1 | 4 | 1.13 | 1 | 0 | 0 | 25 | 13.8 | 1534.2 | 864.1 | 1929.7 | 0.146 |
| P04 | T2 | 34.38 | 20.52 | 5 | 5 | 1 | 32 | 20.49 | 920.4 | 865.9 | 1278.2 | 0.133 |
| P04 | T3 | 32.26 | 21.03 | 6 | 0 | 4 | 31 | 19.08 | 923.9 | 728.4 | 1547.1 | 0.16 |
| P05 | T1 | 11.11 | 3.72 | 3 | 0 | 0 | 27 | 14.4 | 1445 | 894.6 | 1899.9 | 0.154 |
| P05 | T2 | 31.03 | 13.21 | 7 | 1 | 1 | 29 | 14.79 | 1613.3 | 862.3 | 2156.5 | 0.164 |
| P05 | T3 | 57.14 | 24.62 | 14 | 1 | 1 | 28 | 13.68 | 1610.6 | 995.9 | 2063 | 0.182 |

## Most frequent errors

| type | reference | output | task | count |
|---|---|---|---|---|
| insert |  | pusat lalu kita akan menangkapi perangkat yang | T1 | 1 |
| substitute | putaran poros engkol | terjadi di sini | T1 | 1 |
| substitute | hisap | isap | T2 | 1 |
| substitute | silinder | cilinder | T2 | 1 |
| insert |  | memercikan | T2 | 1 |
| substitute | memercikkan api | air tapi | T2 | 1 |
| substitute | pembakaran | pembangkaran | T2 | 1 |
| substitute | mendorong | menggantikan | T2 | 1 |
| substitute | kilometer | km | T3 | 1 |
| substitute | dibersihkan | dikesingkan | T3 | 1 |
| substitute | bab | bap | T3 | 1 |
| insert |  | sampai jumpa di | T3 | 1 |
| substitute | materi | matahari | T1 | 1 |
| substitute | raden | radin | T1 | 1 |
| insert |  | ke | T1 | 1 |
| substitute | ketiga | tiga | T1 | 1 |
| substitute | brantas | berantas | T1 | 1 |
| substitute | raja hayam | keraja hayamuruk | T2 | 1 |
| delete | wuruk |  | T2 | 1 |
| substitute | patih gajah mada gajah mada | mekat gajamahda gajamahda tuh kena | T2 | 1 |
| delete | terkenal |  | T2 | 1 |
| substitute | sumpah palapa | sopa palapak | T2 | 1 |
| insert |  | terima kasih kerana menonton | T2 | 1 |
| substitute | hayam wuruk wafat | hayamuru kua fath | T3 | 1 |
| substitute | buddha | buda | T3 | 1 |
