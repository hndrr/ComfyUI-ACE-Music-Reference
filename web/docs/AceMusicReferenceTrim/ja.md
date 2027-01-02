[ACE Music](https://acemusic.ai) のサンプリング後に新しい曲だけを取り出します。

## 接続

1. **ACE Music Flash Reference Latent** を使った標準 **KSampler** の出力を **samples** につなぎます。
2. **song** とチェックポイントの `VAE` を **VAE Decode Audio** に渡し、**Save Audio (Advanced)** で保存します。

## 注意点

- 先頭の参照区間と区切りの無音をフレーム単位で取り除き、ノイズマスクを外して音声の時間情報を戻します。
- 秒数の入力は不要です。
- 長さの情報がない場合や途中で長さが変わった場合は、**KSampler** を直接つなぎ、入力側に参照用の `LATENT` を使っているか確認してください。

## エラーにならない接続ミス

- **Trim Reference** を通さずにデコードすると、曲の先頭に参照音源と無音が残ります。
- **KSampler** に別の枝や元の `CLIP` の `CONDITIONING` を渡すと、別の曲のコードが途中で切れた状態で使われることがあります。
