# 推論PC 2台の環境構築と単体試験

台車なし・外部キャリブレーション前に、各PCでGPU推論とプログラムの起動を確認する。Jetson側の作業、ROS 2の導入、目標座標の送信は含めない。C1の配信がなくても単体試験まで進められる。

| 作業するPC | クローン元 | 仮想環境 | 読む順序 |
|---|---|---|---|
| Florence-2用 | [florence2_work の feat/c1-capture](https://github.com/Shuma-s58/florence2_work/tree/feat/c1-capture) | ~/florence2_work/.venv310 | 1 → 2 → 3 → 4 → 6 |
| YOLO-World用 | [landing_estimation の main](https://github.com/Shuma-s58/landing_estimation/tree/main) | ~/yolo_venv | 1 → 2 → 3 → 5 → 6 |

Ubuntu 20.04以降のx86_64、NVIDIA GPU、Bashを想定する。以下は新規PC向け。既に同名のフォルダがある場合は上書きせず、2章の既存環境の確認を先に行う。

## 1. 両PCで環境を確認する

### 1.1 OS、GPU、ストレージ、ネットワーク

```bash
cat /etc/os-release
uname -m
nvidia-smi
df -h "$HOME"
free -h
hostname -I
timedatectl status
```

- OSとCPUアーキテクチャ、GPU名、ドライバー、空きVRAM、ホームの空き容量を記録する。
- この手順の検証環境は RTX 3050 Laptop 6 GB、ドライバー560.35.05、Python 3.10.22、PyTorch 2.6.0+cu126。GPU型番は一例。
- `nvidia-smi` が失敗したら、先にOS側のGPU認識とドライバーを確認する。表示されるCUDA Versionと、後で確認するPyTorchのCUDA版は異なる場合がある。
- 初回はパッケージとモデルをダウンロードする。ディスクに十分な空きを確保する。通信試験では各PCのLAN側IPを使い、時刻同期が有効であることを確認する。

### 1.2 既存のPython環境とツール

```bash
printf 'VIRTUAL_ENV=%s\n' "${VIRTUAL_ENV:-未選択}"
command -v python3
python3 --version
command -v python3.10 && python3.10 --version
command -v uv && uv --version
command -v git && git --version
```

他プロジェクトの仮想環境が有効なら、作業用に新しいターミナルを開くか、先にその環境を終了する。システムPythonの置き換えや `sudo pip` は不要。

必要なツールが不足している場合は以下を実行する。

```bash
sudo apt update
sudo apt install -y git curl ca-certificates libgl1 libglib2.0-0
```

YOLO-World用PCでUSBカメラを使う場合は次も導入する。

```bash
sudo apt install -y v4l-utils
```

### 1.3 Python 3.10の用意

`python3.10 --version` が成功する場合は既存の3.10を使う。見つからなければ、まず既存のuv管理環境を探す。

```bash
export PATH="$HOME/.local/bin:$PATH"
command -v uv && uv python find --managed-python 3.10
```

uv自体がない場合だけ、[uv公式の導入手順](https://docs.astral.sh/uv/getting-started/installation/)に従ってインストールする。

```bash
curl -LsSf https://astral.sh/uv/install.sh -o /tmp/uv-install.sh
sh /tmp/uv-install.sh
export PATH="$HOME/.local/bin:$PATH"
```

3.10が未導入の場合だけ、[uvでPythonをインストール](https://docs.astral.sh/uv/guides/install-python/)する。

```bash
uv python install 3.10
```

以下で仮想環境作成用の実行ファイルを選ぶ。2章も同じターミナルで行う。

```bash
PY310="$(command -v python3.10 || uv python find 3.10)"
"$PY310" -c 'import sys; print(sys.executable, sys.version); assert sys.version_info[:2] == (3, 10)'
```

## 2. 担当するリポジトリだけをクローンする

### 2.1 Florence-2用PC

```bash
cd "$HOME"
git clone --branch feat/c1-capture https://github.com/Shuma-s58/florence2_work.git
cd ~/florence2_work
git branch --show-current
git rev-parse --short HEAD
"$PY310" -m venv .venv310
source .venv310/bin/activate
```

ブランチ表示は `feat/c1-capture`。このブランチには時刻付きC1入力、撮影要求受付、通信テストが含まれる。

### 2.2 YOLO-World用PC

```bash
cd "$HOME"
git clone --branch main https://github.com/Shuma-s58/landing_estimation.git
cd ~/landing_estimation
git branch --show-current
git rev-parse --short HEAD
"$PY310" -m venv "$HOME/yolo_venv"
source ~/yolo_venv/bin/activate
```

ブランチ表示は `main`。仮想環境はリポジトリの外に作成する。

### 既存環境を使う場合

リポジトリ内で以下を実行する。作業中の変更がある場合はそのまま残す。既存環境を削除したり、別のブランチを上書きしたりする必要はない。

```bash
git remote get-url origin
git status -sb
git branch --show-current
```

URLとブランチが表と一致し、専用環境が既にあれば、該当する節の `source` だけを実行する。既存の作業を保持したまま別のブランチを確認したい場合は別ディレクトリにクローンする。

## 3. 両PCで専用環境に依存パッケージを導入する

各PCで2章の該当リポジトリに移動し、専用環境が有効な状態で実行する。

```bash
pwd
python -c 'import sys; print(sys.executable); assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3,10)'
python -m pip --version
```

表示されたPythonとpipの両方が対象の仮想環境内にあることを確認する。違う場合はインストールを進めない。

### 3.1 GPU版PyTorch

[PyTorch公式の過去バージョン一覧](https://pytorch.org/get-started/previous-versions/)にある2.6.0のCUDA 12.6用構成を使う。既に同じ組み合わせで動作している場合は再インストール不要。

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu126
```

### 3.2 プロジェクト別の依存関係

**Florence-2用PCのみ**

```bash
cd ~/florence2_work
python -m pip install -r requirements.txt
```

**YOLO-World用PCのみ**

動作確認環境に合わせて主要パッケージと、テキスト指定で使うUltralytics版CLIPのコミットを固定する。

```bash
cd ~/landing_estimation
python -m pip install -r requirements.txt \
  numpy==1.26.4 opencv-python==4.11.0.86 ultralytics==8.4.233 \
  "clip @ git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
```

### 3.3 共通の動作確認

```bash
python -m pip check
python - <<'PY'
import sys, cv2, torch, torchvision
print("Python", sys.executable)
print("OpenCV", cv2.__version__)
print("PyTorch", torch.__version__, "TorchVision", torchvision.__version__)
print("CUDA", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA unavailable"
print(torch.cuda.get_device_name(0))
print(torch.ones(1, device="cuda"))
PY
```

`No broken requirements found.`、`available True`、GPU名、`cuda:0` のテンソルが確認できれば次へ進む。

## 4. Florence-2用PCの単体試験

### 4.1 撮影要求の模擬通信

```bash
cd ~/florence2_work
source .venv310/bin/activate
python -m unittest -v test_c1_capture
```

ローカルHTTP通信の4件が `OK` になることを確認する。実カメラやモデルは使わないため、次の推論試験も行う。

### 4.2 C1配信を使わないGPU推論

紫色の柱が2本写った画像を `~/pillar_test.jpg` に用意する。初回はモデルを取得するためインターネット接続が必要。次の例ではC1サーバーと同じモデルとプロンプトを指定する。

```bash
python - <<'PY'
from pathlib import Path
from PIL import Image, ImageOps
from florence2_pillars_image import PillarDetector, estimate_pillars
from florence2_pillars_server import MODEL

with Image.open(Path.home() / "pillar_test.jpg") as src:
    image = ImageOps.exif_transpose(src).convert("RGB")
detector = PillarDetector(MODEL, "cuda", "float16")
regions = detector.detect(image, 256, "Purple pillar.")
print("候補数", len(regions))
print(estimate_pillars(regions, image.size, 0.66, 700.0))
PY
```

候補数と推定結果が表示されれば推論は完了。`valid=True` は柱の組を使った推定が成立したことを示す。柱間隔0.66 m、焦点距離700 pxは既定の仮定であり、距離精度の確認は別途行う。

### 4.3 任意の接続試験 — 既にC1配信がある場合のみ

`~/.config/robot_network.json` を両PCで用意する。下の例のIPを実際の配信元とFlorence-2用PCのLAN側IPv4アドレスに変更する。既存ファイルがあれば内容を確認する。

```bash
mkdir -p ~/.config
nano ~/.config/robot_network.json
```

```json
{
  "jetson_ip": "192.168.1.10",
  "florence_ip": "192.168.1.20"
}
```

Florence-2用PCのブラウザで配信元の `http://192.168.1.10:8000/video` を確認してから、以下を実行する。信頼できるLANで使用する。

```bash
cd ~/florence2_work
source .venv310/bin/activate
python florence2_pillars_server.py
```

`Ready for POST /capture` が表示されれば要求受付が開始されている。設定ファイルがないと既定のローカルカメラ4で連続推論になる。設定を使わない場合は起動時に `--c1-url http://配信元のIP:8000/video` を指定する。

モデルの起動確認だけでは画像の受信成功は判断できない。撮影要求が届いた後、同じPCで `http://localhost:8000/result` と `http://localhost:8000/image` を開く。初回要求前に画像がないのは正常。終了は Ctrl+C。

## 5. YOLO-World用PCの単体試験

### 5.1 カメラを使わないテスト

```bash
cd ~/landing_estimation
source ~/yolo_venv/bin/activate
python -m unittest -v test_landing
python main.py --demo
```

11件のテストが `OK` になり、デモの最終結果が `valid=true`、`x_m ≈ 0.221`、`y_m ≈ -0.111` になることを確認する。デモは画像認識や外部送信を行わない。

### 5.2 YOLO-WorldのモデルとGPUを確認

初回はYOLO-WorldとCLIPの重みを取得する。以下はメモリ上の画像2枚で推論し、出力先がGPUか確認する。物体の検出精度は次の手順で確認する。

```bash
python - <<'PY'
import numpy as np
from ultralytics import YOLOWorld
model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["ball"])
frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(2)]
results = model.predict(frames, device=0, verbose=False)
assert len(results) == 2 and all(r.boxes.data.is_cuda for r in results)
print("YOLO-World OK", model.predictor.device)
PY
```

### 5.3 C2の識別とフォーカス固定

```bash
v4l2-ctl --list-devices
ls -l /dev/v4l/by-id/
```

内部校正に使用した **Microsoft LifeCam HD-5000** の映像用デバイスを確認する。以下の6は例。接続先PCで番号が変わるため、該当機種の `video-index0` の番号に置き換える。

```bash
export C2_INDEX=6
C2_DEVICE="/dev/video${C2_INDEX}"
v4l2-ctl -d "$C2_DEVICE" -D
v4l2-ctl -d "$C2_DEVICE" --list-ctrls | grep focus
```

この個体の校正条件は640×480、手動フォーカス9。機種と個体を確認してから次を実行する。自動解除と値設定は別コマンドに分ける。

```bash
v4l2-ctl -d "$C2_DEVICE" --set-ctrl focus_automatic_continuous=0
sleep 0.5
v4l2-ctl -d "$C2_DEVICE" --set-ctrl focus_absolute=9
v4l2-ctl -d "$C2_DEVICE" --get-ctrl focus_automatic_continuous,focus_absolute
```

自動設定が0、フォーカスが9なら完了。USB再接続後は再確認する。確認したGitHubのmainには手元で追加したフォーカス自動復元機能が含まれていないため、クローン直後は `python cameras.py` による固定を前提にしない。

### 5.4 C2でボールを検出する

同じターミナルで実行する。GUI表示ができるデスクトップ環境が必要。C1、ネットワーク設定、実機用config.jsonは不要。

```bash
python - <<'PY'
import os
import cv2
from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["ball"])
cap = cv2.VideoCapture(int(os.environ["C2_INDEX"]), cv2.CAP_V4L2)
try:
    if not cap.isOpened():
        raise RuntimeError("C2を開けません")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while True:
        ok, frame = cap.read()
        if not ok or frame.shape[:2] != (480, 640):
            raise RuntimeError("C2の映像または解像度を確認してください")
        result = model.predict(frame, device=0, conf=0.35, imgsz=640, verbose=False)[0]
        cv2.imshow("C2 YOLO-World", result.plot())
        if cv2.waitKey(1) & 255 in (27, ord("q")):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
PY
```

ボールに検出枠が付くことを確認する。終了は映像ウィンドウで Q または Esc。予測結果は送信しない。

### 5.5 後日の実機試験用に引き継ぐもの

- 元PCの `~/landing_estimation/config.json` と、そこから参照する校正結果を別途コピーする。config.jsonはGit管理外。テンプレートは仮想カメラ用なので実測値の代わりに使わない。
- 公開版では `c2_device` を移行先のC2番号に合わせる。デバイス番号とフォーカス値は別の設定。
- 外部校正前は `calibrated` を `false` のままにする。`python main.py` と `python main.py --no-post` はどちらも実機校正が必要。
- 新しいPCでは仮想環境を作り直す。モデルの重みと `~/.config/robot_network.json` はクローンに含まれない。

## 6. 完了チェック

| 確認項目 | Florence-2用PC | YOLO-World用PC |
|---|---|---|
| OS、GPU、空き容量、Python 3.10を確認 | □ | □ |
| 指定ブランチと専用環境を確認 | □ | □ |
| pip checkとCUDAテンソル生成に成功 | □ | □ |
| 模擬通信または軌道テストに合格 | □ 4件 | □ 11件 |
| モデルのGPU推論に成功 | □ 静止画 | □ 2画像 |
| 実カメラ確認 | □ C1配信がある場合のみ | □ C2のフォーカスと検出枠 |

作業後は各ターミナルで `deactivate` を実行すると仮想環境を終了できる。次回以降はクローンや依存関係の再インストールを省略し、4章または5章から開始する。
