# Wi-Fi 認識済み画像配信
PC側の既存RTX3050版 florence2_pillars_image.py を使用する。既存カメラ版は変更不要。

PC: `python florence2_pillars_server.py --camera 4` (Python 3.10、CUDA、FP16、community base、最短0.1秒間隔)。
Jetson: client冒頭の SERVER を PC の Wi-Fi IP に変更し `python3 florence2_pillars_client.py`。OpenCV GUI と NumPy が必要。Q/Escで終了。

`/image` は推論に使ったフレームに枠・距離・横ずれ・時間を描画したJPEGのみ。`/result` は従来のJSON。生画像の配信・保存なし。最新結果のみ保持。5秒を超えた結果は無効表示。遅い推論では STALE_SECONDS を調整する。
PCのIPは `hostname -I` で確認。8000番ポートを使用し、同じWi-Fiの信頼できるネットワーク内で使用する（認証・暗号化なし）。既存 camera_server.py との同時起動不可。
距離推定の既定値は柱間隔0.66m、焦点距離700px。実機に合わせて調整する。ROS連携なし。

サーバー起動時に各有効IPv4インターフェースの /image と /result URL を表示します。Wi-Fiのインターフェース（wlp... / wlan...）のURLをJetsonで使用してください。初回推論完了前の /image は503になります。

## MJPEG連続配信
PC: `python florence2_pillars_server.py --camera 4`。起動時の Stream URL (`http://PC_IP:8000/video`) をJetsonのブラウザで開くか、clientのSERVERに設定して起動する。`/image` は静止画、`/result` はJSONのまま。推論完了ごとに認識済みJPEGを配信し、生映像は送信しない。clientは5秒間更新がなければSTALE表示、15秒の読み込みタイムアウト後に再接続する。信頼できるLAN内で使用する。

## Jetson C1から要求ごとに柱を検出する（暫定HTTP仕様）

JetsonとPCは別ホストで、それぞれTCP 8000番を使用する。信頼できるLANに限定する。
PC側にROS 2は不要。従来の連続推論は `--c1-url` を指定しなければ従来通り動く。

1. Jetsonで既存のカメラサーバーを停止し、FlaskとOpenCVがある環境で
   `python3 jetson_c1_server.py --camera 4` を起動する。Python 3.7以上を使用する。
   同じカメラの最新画像を複数のクライアントに配信する。
2. 推論PCで次を実行する。JETSON_IPはJetsonのIPに置き換える。

   ```sh
   python florence2_pillars_server.py --c1-url http://JETSON_IP:8000/video --capture-timeout 15 --prompt 'Purple pillar.'
   ```

3. モデルのロード後、Jetsonで下記を実行する。PC_IPは推論PCのIPに置き換える。
   ブリッジ実装時はmissionの要求JSONをそのまま送る。

   ```sh
   curl --max-time 20 -H 'Content-Type: application/json' \
     -d "{\"request_id\":\"$(cat /proc/sys/kernel/random/uuid)\",\"purpose\":\"reference\",\"requested_stamp_ns\":$(date +%s%N)}" \
     http://PC_IP:8000/capture
   ```

### 入力と時刻

C1はHTTP JPEGまたはMJPEG。各JPEGに `Content-Type: image/jpeg`、`Content-Length`（最大8 MiB）、
`X-Frame-Id`（非負整数）、`X-Capture-Stamp-Ns`（JetsonのUnix時刻、ns）が必要。
時刻のない旧配信は拒否する。付属サンプルの時刻はJetsonのread完了直後で、露光時刻とは差がある。
要求ごとに接続し、切断時は期限内で再接続する。要求時刻以下の画像は破棄する。
PCは要求時刻＋受付後の経過時間＋1秒を超える画像を保守的に拒否するため、
要求の配送遅延が1秒を超えると正常な画像も拒否し得る。Jetsonでも受信時に現在時刻と照合する。

### POST /capture

- 要求はJSON（最大8192バイト）。request_idは空でない文字列、requested_stamp_nsは正の整数、
  purposeはreference / outbound / return / correction / verify。
- HTTP 200の成功時は `valid=true` と request_id、source_id（PCプロセスごと）、frame_id、
  capture_stamp_ns、range_m、offset_px、offset_m（画像右が正）、inference_time_s を返す。
  柱間隔0.66 m、焦点距離700 pxの仮定は実機で要確認。
- 検出失敗、時刻欠落、期限超過などもHTTP 200で `valid=false`、request_id、source_id、reasonを返す。
  不正要求は400、同一IDで内容が異なる場合は409、別要求を処理中なら503。
  同一IDの再送は処理を共有し、直近128件は失敗を含めて再利用する。
  期限超過後の再試行には新IDを使う。実行中の推論は終了まで503の原因となり、遅れた結果は破棄する。
- GET /result、/image、/videoは確認用。要求ごとに更新され、C1モードのage_sはnull。
  制御にはPOSTの応答を使用し、ID・時刻・送信元・validを検証する。

ローカル試験は `python3 -m unittest -v test_c1_capture`。実機やGPUを使わず模擬配信で確認する。

## 引数なしの起動

3台それぞれに `~/.config/robot_network.json` を作成する。
`robot_network.example.json` の2つのIPv4アドレスを実機の値に置き換えて使用する。
jetson_ip はJetson、florence_ip はFlorence推論PC。ポートは各カメラ・推論8000、落下受信8100。

- Jetsonで `python3 jetson_c1_server.py`（カメラ4）。
- 推論PCで `python florence2_pillars_server.py`。設定があればJetsonの /video を利用する要求駆動モード。
- 設定がなければ従来の連続推論。明示的な `--camera 4` や `--c1-url URL` は設定より優先する。
- Jetsonのブリッジは目標配信が既定で有効。試験時は `ros2 run robot_network_bridge bridge --ros-args -p publish_goals:=false`。
