標準の **KSampler** 用に、参照部分をマスクした音声の潜在表現を用意します。

1. 参照付き CLIP を使った **ACE Music Flash Generate Music** の CONDITIONING を直接つなぎます。
2. 同じ CONDITIONING を KSampler の **positive** と **negative** に渡し、**CFG 1** にします。
3. このノードの **LATENT** を KSampler の **latent_image** に、チェックポイントの MODEL を **model** につなぎます。
4. 従来と同じ設定は Generate Music と同じ seed、**15ステップ**、**ab3**、**simple**、**denoise 1** です。
5. 出力を **ACE Music Flash Trim Reference** に渡します。

実際に生成された音楽コードから長さを決めます。Generate Music の **seconds** は参照と無音を含むため、未接続で構いません。Empty Latent Audio は使いません。

ノイズマスクで先頭の参照を保護します。歌声と曲調を併用した場合は、先頭に歌声を置き、曲調はプロンプトに入れます。同じ枝の CONDITIONING を1つだけ使ってください。
