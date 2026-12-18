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
