[ACE Music](https://acemusic.ai) の参照部分をマスクした音声の潜在表現を、**KSampler** 用に用意します。

## 接続

1. 参照付き `CLIP` を使った **ACE Music Flash Generate Music** の `CONDITIONING` を直接つなぎます。
2. 同じ `CONDITIONING` を KSampler の **positive** と **negative** に渡し、**CFG 1** にします。
3. このノードの **LATENT** を KSampler の **latent_image** に、チェックポイントの `MODEL` を **model** につなぎます。
4. 統合ノード **Voice & Style Reference** に合わせるには、Generate Music と同じ seed を使い、**15ステップ**、**ab3**、**simple**、**denoise 1** にします。
5. 出力を **ACE Music Flash Trim Reference** に渡します。

## 注意点

- 実際に生成された音楽コードから長さを決めます。
- Generate Music の **seconds** は参照と無音を含むため、未接続で構いません。
- **Empty Latent Audio** は使いません。
- ノイズマスクで先頭の参照を保護します。歌声と曲調を併用した場合は、先頭に歌声を置き、曲調はプロンプトに入れます。
- 同じ枝の `CONDITIONING` を1つだけ使ってください。

## エラーにならない接続ミス

- **Trim Reference** を通さずにデコードすると、曲の先頭に参照音源と無音が残ります。
- **KSampler** に別の枝や元の `CLIP` の `CONDITIONING` を渡すと、別の曲のコードが途中で切れた状態で使われることがあります。
