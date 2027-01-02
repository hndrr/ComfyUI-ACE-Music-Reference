歌声や曲調を公式の [ACE Music](https://acemusic.ai) Flash ノードに渡します。片方だけでも使えます。

## 接続

1. 同じ ACE Music v1 Flash チェックポイントの CLIP と VAE をつなぎます。
2. 分離した歌声を `voice_audio`、伴奏や歌入りの曲を `style_audio` につなぎます。使わない入力は外します。
3. **clip** を **ACE Music Flash Generate Music** につなぎ、新しい曲の説明、歌詞、秒数、seed を公式ノードに入力します。参照なしで別の曲を作る枝には、チェックポイントの元の CLIP をつなぎます。
4. **reference_ranges** を **Preview as Text** につなぐと、元の音源で使った区間を秒単位で確認できます。

## 参照区間

音源ごとに開始と終了を秒で指定します。たとえば 1 と 9 で8秒間です。**3〜20秒間** を選びます。両方を `-1` にすると自動選択、終了だけを `-1` にすると指定位置から終わりを探します。表示される区間は0.08秒単位に長さをそろえた結果で、後ろに足す無音を含みません。

歌声を使うときは、その区間で歌っている言葉だけを **voice_lyrics** に書きます。自動選択の区間を先に調べるには、空欄のまま実行してください。エラーに表示された区間の書き起こしと、新しい歌詞を入力して再実行します。

[ACE Music v1 Flash の利用規定（Exhibit A 第2項）](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE#L236)では、実在する特定の歌手やアーティストの声・名前・肖像を、本人の事前の同意なくまねることを禁じています。未成年の場合は親または保護者、故人の場合は権利者の同意が必要です。

また、実在の人が作っていない生成物を、その人の作品や実演として示すことも禁じています。

## 曲調と楽譜

- **slot** は今のプロンプトに曲調を入れます。
- **turn** は前の会話の例として渡します。歌声と併用するときのおすすめです。
- **both** は同じ曲調を両方の方法で渡します。

従来と同じ設定にするには、歌声ありなら **generate missing ABC** をオン、曲調だけならオフにします。楽譜を別に作る場合は **ACE Music Flash Generate ABC** に同じ CLIP と曲の設定を渡し、Generate Music の **use supplied plan** を選んで ABC と plan を接続します。

**歌声を参照するとき**は、同じ参照付き CLIP と同じ歌詞で作った ABC だけを使ってください。楽譜の先頭には参照区間も必要です。元の CLIP で作った ABC や手書きの ABC は、接続できても使わないでください。

Generate Music の CONDITIONING を **ACE Music Flash Reference Latent** と KSampler に渡します。
