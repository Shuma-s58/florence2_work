# 外部キャリブレーション前の起動・動作確認手順書

対象は **台車なし、C1・C2の内部校正済み、外部校正前** の構成。カメラは仮置きで固定する。

今回の合格条件は次の2つ。

- C1の実画像で柱を認識し、手動で与えた目標に対して往路と帰還の速度指令を確認できる。
- C2の実画像でボールを検出でき、模擬軌道から落下位置を計算できる。

実際の走行距離や帰還精度、実画像からの落下位置推定は今回の対象外。

## 1. 構成と起動順

| 順番 | 機器 | 起動するもの | 確認の目安 |
|---|---|---|---|
| 1 | Jetson | jetson_c1_server.py | 別PCからC1の映像が見える |
| 2 | Florence-2用PC | florence2_pillars_server.py | Ready for POST /capture |
| 3 | Jetson | robot_network_bridge | HTTP受信先と設定がログに出る |
| 4 | Jetson | omni_return_sim の mission | 柱を認識して READY になる |
| 5 | Jetson | 手動目標とタスク完了通知 | 速度指令を確認して DONE になる |
| 6 | YOLO-World用PC | cameras.py とボール検出 | C2のフォーカス9と検出枠を確認 |
| 7 | YOLO-World用PC | main.py --demo | 模擬データの着地点を確認 |

手順6・7は手順1〜5と独立して実行できる。サーバーやROS 2ノードは起動したまま、次の操作には別のターミナルを使う。

```mermaid
flowchart LR
    C1[C1] --> J[Jetson カメラサーバー]
    J -->|MJPEG| F[Florence-2]
    B[Jetson 通信ブリッジ] -->|撮影要求| F
    F -->|推定結果| B
    B <-->|ROS 2| M[mission]
    G[手動目標] -->|/goal_pose| M
    M --> T["/test/cmd_vel"]
    C2[C2] --> Y[YOLO-World 単体検出]
```

## 2. 事前準備

- モータードライバーは起動しない。速度指令はテスト専用の `/test/cmd_vel` に出す。
- 他の実機のROS 2ノードや目標送信元と混在しない環境で試験する。HTTPは信頼できるLAN内で使用する。
- JetsonのROS 2用ターミナルでは毎回、使用するROS 2とビルド済みワークスペースの `setup.bash` を読み込む。Humbleの例は `source /opt/ros/humble/setup.bash`。
- C1はUSB Camera、C2はMicrosoft LifeCam HD-5000。内部校正時の解像度は両方640×480。接続先によってデバイス番号は変わる。
- 落下推定用PCには校正済みの `~/landing_estimation/config.json` をコピーする。Git管理外のため、リポジトリの取得だけでは付属しない。外部校正が済むまで `calibrated` は `false` のままにする。

### IPアドレスとカメラ番号の確認

```bash
hostname -I
v4l2-ctl --list-devices
```

各PCで以下のファイルを確認する。既存設定がある場合は実際のIPアドレスと照合する。

```bash
mkdir -p ~/.config
nano ~/.config/robot_network.json
```

記入例。アドレスは各機器の実際のLAN側IPv4アドレスに置き換える。

```json
{
  "jetson_ip": "192.168.1.10",
  "florence_ip": "192.168.1.20"
}
```

| ホスト | ポートとパス | 用途 |
|---|---|---|
| Jetson | 8000 /video | C1の時刻付き生映像 |
| Florence-2用PC | 8000 /capture | 撮影要求の受付 |
| Jetson | 8100 /ready、/landing | 落下推定との連携用。今回は予測を送信しない |

## 3. C1の配信と柱検出

### ① Jetson・ターミナル1

```bash
cd ~/florence2_work
python3 jetson_c1_server.py
```

既定はカメラ番号4。C1が /dev/video0 なら、代わりに `python3 jetson_c1_server.py --camera 0` を実行する。旧版の camera_server.py と同時起動しない。

別PCのブラウザで `http://192.168.1.10:8000/video` を開く。IPはJetsonの実際の値に変更する。映像が更新され、柱が2本とも画面内に収まるようにする。帰還確認までカメラと柱は動かさない。

### ② Florence-2用PC

```bash
cd ~/florence2_work
source .venv310/bin/activate
python florence2_pillars_server.py
```

`Ready for POST /capture` が表示されるまで待つ。表示されない場合はネットワーク設定を確認する。既定の検出対象は `Purple pillar.`。

撮影要求が届くたびに認識結果が更新される。初回要求より前は認識済み画像がなくても正常。

| Florence-2用PCのブラウザで開くURL | 内容 |
|---|---|
| http://localhost:8000/video | 認識結果のMJPEG |
| http://localhost:8000/image | 最新の認識画像 |
| http://localhost:8000/result | 最新の推定結果JSON |

## 4. JetsonでROS 2を起動

### ③ ターミナル2・通信ブリッジ

初回または変更後にビルドする。

```bash
cd ~/robot_network_bridge
colcon build --base-paths . --packages-select robot_network_bridge --symlink-install
```

今回は手動目標だけで試すため、自動目標配信を一時的に無効にする。柱の撮影要求と結果の中継は有効なまま。

```bash
cd ~/robot_network_bridge
source install/setup.bash
ros2 run robot_network_bridge bridge --ros-args -p publish_goals:=false
```

通常の引数なし起動では目標配信が有効になる。この試験では上のコマンドを使用する。

### ④ ターミナル3・ミッション制御

omni_return_sim をビルドしたワークスペースの `install/setup.bash` を読み込んでから実行する。

```bash
ros2 launch omni_return_sim real_robot.launch.py \
  local_vision:=false \
  cmd_vel_topic:=/test/cmd_vel
```

外部のFlorence-2を使い、速度指令だけをテスト用トピックに切り替える。目標入力は通常の `/goal_pose` のまま。

### 状態と通信の確認

次のコマンドは各行を別ターミナルで実行する。撮影要求と結果は単発なので、初回を見たい場合はミッション起動前から監視する。

```bash
ros2 topic echo /mission/state
ros2 topic echo /florence2/capture_request
ros2 topic echo /florence2/estimate
ros2 topic echo /goal_pose
ros2 topic echo /test/cmd_vel
```

基準画像の推定が `valid=true` になり、状態が `INITIALIZING → READY` へ進むことを確認する。READYにならない場合は目標を送らず、推定結果の reason と /mission/state を確認する。

## 5. 台車なしの往路・帰還テスト

### ⑤ READYになったら目標を1回送信

`/test/cmd_vel` の監視を開始してから、別ターミナルで実行する。

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: 'home'}, pose: {position: {x: 0.3, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}"
```

home原点からX方向に30 cmの目標。補正量がほぼゼロなら、既定速度で linear.x が約0.15 m/sとなり、約2秒後にゼロに戻る。台車がなくても時間経過で WAIT に進む。

### WAITになったらタスク完了を通知

```bash
ros2 service call /mission/task_done std_srvs/srv/Trigger "{}"
```

往路と逆方向の速度指令、停止、再撮影、補正判定、最終確認の順に確認する。

```text
INITIALIZING → READY → WAIT_OUTBOUND_IMAGE → OUTBOUND → WAIT
  → タスク完了通知 → WAIT_RETURN_IMAGE → RETURN → 静定・補正・最終確認 → DONE
```

ABORTになった場合は /mission/state の reason を記録する。固定カメラでDONEになっても実際の帰還精度は評価できない。

## 6. YOLO-World用PCでの独立試験

### ⑥ C2のフォーカス確認

```bash
cd ~/landing_estimation
python3 cameras.py
```

NumPyとOpenCVが必要。設定済みの .bashrc で自動実行している場合でも、出力を確認するには上のコマンドを使う。

```text
INFO:root:C2 /dev/video6 autofocus off, focus=9
C2 OK (640, 480)
```

番号は接続先によって異なる。校正したLifeCam HD-5000だけを接続し、同型機を複数接続しない。

### C2でボールを検出

以下は本番と同じモデルとC2のカメラ取得処理を使用する。C1、Jetson、外部校正は不要。映像を表示できるデスクトップ環境で実行する。終了は映像ウィンドウで Q または Esc。

```bash
cd ~/landing_estimation
source ~/yolo_venv/bin/activate
python - <<'PY'
import json
from pathlib import Path

import cv2
from ultralytics import YOLOWorld
from cameras import local

cfg = json.loads(Path("config.json").read_text())
model = YOLOWorld(cfg["weights"])
model.set_classes([cfg["target"]])
frames = local(cfg)
try:
    for _, frame in frames:
        result = model.predict(frame, conf=cfg["confidence"], imgsz=640, verbose=False)[0]
        cv2.imshow("C2 YOLO-World", result.plot())
        if cv2.waitKey(1) & 255 in (27, ord("q")):
            break
finally:
    frames.close()
    cv2.destroyAllWindows()
PY
```

ボールを映して検出枠を確認する。この試験では落下位置を計算せず、目標座標も送信しない。

### ⑦ 模擬データで軌道計算を確認

```bash
cd ~/landing_estimation
source ~/yolo_venv/bin/activate
python main.py --demo
```

カメラとネットワークを使わず、模擬軌道から着地点を計算する。最終結果の目安は `valid=true`、`x_m ≈ 0.221`、`y_m ≈ -0.111`。

**外部校正前は実機用の `python main.py` と `python main.py --no-post` は使用しない。** どちらも実測したカメラの位置と姿勢が必要。

## 7. 終了とチェックリスト

速度指令がゼロに戻ったことを確認後、ミッション、ブリッジ、Florence-2、C1配信の順に各ターミナルで Ctrl+C を押す。監視コマンドも Ctrl+C で終了する。

- [ ] C1の映像を別PCで受信できる
- [ ] Florence-2が撮影要求を受け、柱2本の距離と横ずれを返す
- [ ] Jetsonが推定結果を受けてREADYになる
- [ ] 手動目標に対して /test/cmd_vel に往路の指令と停止が出る
- [ ] WAITでタスク完了を通知できる
- [ ] 帰還の速度指令、補正判定、DONEを確認できる
- [ ] C2が640×480、手動フォーカス9で起動する
- [ ] YOLO-Worldが実画像のボールを検出する
- [ ] デモで模擬軌道の着地点が得られる

## 8. 外部校正後の試験項目

本番位置で両カメラを固定し、home基準の位置・姿勢と時刻同期を確認する。その後、実画像による3次元復元、時系列追跡、打ち出しと返球の判定、落下予測、Jetsonへの自動送信を順に試験する。台車を使用した到達時間と帰還精度の検証は別途行う。
