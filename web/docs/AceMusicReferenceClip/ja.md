歌声や曲調を ComfyUI の [ACE Music](https://acemusic.ai) Flash ノード（`TextEncodeAceMusicFlash` / `KSampler`）に渡します。

片方だけでも使えます。

## 接続

1. 同じ ACE Music v1 Flash チェックポイントの `CLIP` と `VAE` をつなぎます。
2. 分離した歌声を `voice_audio`、伴奏や歌入りの曲を `style_audio` につなぎます。使わない入力は外します。
3. **clip** を **ACE Music Flash Generate Music** につなぎ、新しい曲の説明・歌詞・秒数・seed をそこに入力します。
   - 参照なしで別の曲を作る枝には、チェックポイントの元の `CLIP` をつなぎます。
4. **reference_ranges** を **Preview as Text** につなぐと、元の音源で使った区間を秒単位で確認できます。

## 参照区間

- 音源ごとに開始と終了を秒で指定します（例：`1` と `9` で8秒間）。
- **3〜20秒間** を選びます。
- 両方を `-1` にすると自動選択、終了だけを `-1` にすると指定位置から終わりを探します。
- 表示される区間は0.08秒単位に長さをそろえた結果で、後ろに足す無音を含みません。

### 歌声の書き起こし

歌声を使うときは、その区間で歌っている言葉だけを **voice_lyrics** に書きます。

1. 自動選択された区間を先に調べるには、**voice_lyrics** を空欄にして一度実行します。
2. エラーに表示された区間の書き起こしと、新しい歌詞を入力して再実行します。

### 利用規定に関する注意

[ACE Music v1 Flash の利用規定（Exhibit A 第2項）](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236)では、次を禁じています。

- 実在する特定の歌手やアーティストの声・名前・肖像を、本人の事前の同意なくまねること（未成年の場合は親または保護者、故人の場合は権利者の同意が必要）。
- 実在の人が作っていない生成物を、その人の作品や実演として示すこと。

## 曲調と楽譜

- **slot** は今のプロンプトに曲調を入れます。
- **turn** は前の会話の例として渡します。歌声と併用するときのおすすめです。
- **both** は同じ曲調を両方の方法で渡します。

統合ノード **Voice & Style Reference** に合わせるには、歌声ありなら **generate missing ABC** をオン、曲調だけならオフにします。

楽譜を別に作る手順は次のとおりです。

1. **ACE Music Flash Generate ABC** に同じ `CLIP` と曲の設定を渡します。
2. Generate Music の **use supplied plan** を選び、ABC と plan を接続します。

**歌声を参照するときの ABC**

- 同じ参照付き `CLIP` と同じ歌詞で作った ABC だけを使ってください。
- 楽譜の先頭には参照区間も必要です。
- 元の `CLIP` で作った ABC や手書きの ABC は、接続できても使わないでください。

Generate Music の `CONDITIONING` を **ACE Music Flash Reference Latent** と **KSampler** に渡します。

歌声の参照直後に新しい曲が1秒未満で早期終了すると、音楽生成用の seed だけを1ずつ増やして最大5回再試行します。
全6回が早期終了したら、元の値から6以上離れた seed を選ぶか、歌声の参照区間を変えてください。
seed を1だけずらすと、6回中5回は前回と同じ音楽生成用の seed を使います。
