# Florence-2 Work — Jetson Xavier

Florence-2 による OCR・フレーズ指定物体検出を行うための環境構築手順です。

## 1. 対象環境

- Jetson Xavier / Xavier NX
- JetPack 5.x / CUDA 11.4 / Ubuntu 20.04 / Python 3.8
- PyTorch: NVIDIA版 2.1.0a0（JetPack 5.1.2 の例）
- Transformers 4.46.3 / NumPy 1.24.4 / Pillow 10.4.0
- microsoft/Florence-2-base

既存の requirements.txt は新しい環境向けなので、この手順では使用しません。

## 2. 仮想環境の構築

```bash
git clone https://github.com/Shuma-s58/florence2_work.git
cd florence2_work
cat /etc/nv_tegra_release
python3 --version
sudo apt update
sudo apt install -y python3-venv python3-pip libopenblas-dev
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade 'pip<25.1'
```

既にリポジトリを取得している場合は clone を省略してください。

### NVIDIA版 PyTorch

JetPack 5.1.2 の場合：

```bash
python -m pip install 'numpy==1.24.4'
python -m pip install --no-cache-dir \
  https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
```

別の JetPack バージョンでは対応する wheel を [NVIDIA公式ガイド](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) で確認してください。通常の pip install -U torch は NVIDIA 版を上書きする可能性があるため避けます。CPU推論にも同じ NVIDIA 版を使用できます。

### torchvision とその他の依存関係

まず既存の torchvision が import できるか確認します。

```bash
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__)'
```

利用できない場合は NVIDIA 版 torch に対応する torchvision を導入してください。PyTorch 2.1 系には torchvision 0.16 系が対応しますが、Jetson 向けにはビルドが必要な場合があります。通常の pip による torch の自動更新を避けてください。

```bash
python -m pip install 'numpy==1.24.4' 'pillow==10.4.0' 'transformers==4.46.3' 'huggingface_hub[cli]<0.26' einops
python -m pip install --no-deps 'timm==0.9.16'
python -c 'import cv2' || python -m pip install 'opencv-python==4.10.0.84'
python -c 'import torch, torchvision, transformers, timm, einops, cv2; print(torch.__version__, torch.cuda.is_available())'
```

JetPack付属の OpenCV が使える場合は再インストール不要です。timm の依存関係は上記で別途導入する構成です。不足があれば pip check で確認してください。

### GPU確認

```bash
python - <<'PY'
import torch
print(torch.__version__)
print('CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
    print(torch.ones(3, device='cuda') + 1)
PY
```

CPUのみで実行する場合は CUDA が False でも構いません。

## 3. モデル取得

既存の community 版 Florence2-base とは別に Microsoft 版を取得します。

```bash
huggingface-cli download microsoft/Florence-2-base --local-dir Florence2-base-ms
```

trust_remote_code=True はモデルに付属する Python コードを実行します。取得元とコードを確認した上で使用してください。モデルの更新により互換性が変わる可能性があります。

## 4. Python スクリプトの修正

florence2_ocr.py と florence2_phrase.py のモデル読み込みを変更します。既存の argparse、デバイス選択、画像処理、後処理は維持してください。

```python
import torch
from unittest.mock import patch
from transformers import AutoModelForCausalLM, AutoProcessor
from transformers.dynamic_module_utils import get_imports


def fixed_get_imports(filename):
    return [i for i in get_imports(filename) if i != "flash_attn"]

# device は既存の --device 選択処理で決めた値を使用する
# CPU: float32 / CUDA: float16
dtype = torch.float16 if device == "cuda" else torch.float32

with patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(device).eval()

processor = AutoProcessor.from_pretrained(
    args.model, trust_remote_code=True
)
```

既存の Florence2ForConditionalGeneration の import とモデル読み込みを削除してください。flash_attn のチェック回避は、旧形式モデルを eager attention で動かすための対処です。入力テンソルの整数型（input_ids など）は維持し、浮動小数点テンソルだけを dtype に変換します。

## 5. 実行方法

```bash
python florence2_ocr.py --help
python florence2_phrase.py --help
```

各スクリプトのヘルプで画像やフレーズの引数を確認し、既存の実行コマンドに以下のオプションを指定してください。

| 推論方法 | オプション |
| --- | --- |
| GPU | `--model ./Florence2-base-ms --device cuda` |
| CPU | `--model ./Florence2-base-ms --device cpu` |

CPU推論でも Python 3.8 / Transformers 4.46.3 を使用する場合は第4章の変更が必要です。CPU専用の別環境を作る必要はありません。

## 6. 2回目以降

```bash
cd florence2_work
source .venv/bin/activate
```

その後、第5章の実行コマンドを使用します。

## 7. トラブルシューティング

- Florence2ForConditionalGeneration の ImportError: 第4章の変更を確認する。
- flash_attn の ImportError: eager 指定と import チェック回避を確認する。
- CUDA が False: JetPack と wheel の対応および仮想環境を確認する。
- CUDA の kernel エラー: torch と torchvision の CUDA 対応・ビルドの整合性を確認する。CPU推論で切り分ける。
- NumPy の互換性エラー: numpy==1.24.4 を確認する。
- メモリ不足: base モデルを使用し、画像サイズや生成トークン数を抑える。

## 8. 参考資料

- [PyTorch for Jetson](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)
- [Microsoft Florence-2-base](https://huggingface.co/microsoft/Florence-2-base)
- [Transformers 4.46.3](https://huggingface.co/docs/transformers/v4.46.3/index)

この手順は JetPack 5.1.2 を基準とした構成例であり、実機での動作検証は未実施です。

## 9. ROS 2 で柱の距離・横ずれを配信する

既存の ROS 2 環境を使い、柱候補2本の Bounding Box から `/florence2/estimate` に `std_msgs/msg/String` を配信します。Florence-2 の仮想環境で、必要なら既存 ROS 2 の `setup.bash` を source してから import を確認してください。

```bash
cd ~/florence2_work
source .venv/bin/activate
python -c "import rclpy; from std_msgs.msg import String; print('ROS 2 OK')"
```

失敗した場合は Python 環境と ROS 2 の設定を確認してください。既存ライブラリのバージョン変更は不要です。`--ros` を付けない実行では ROS 2 の import は行いません。

```bash
python florence2_pillars_image.py photo.jpg \
  --model ./Florence2-base-ms --device cpu --ros
```

`--pillar-spacing` は柱の実際の中心間隔 [m]、`--focal-length-px` は画像の水平焦点距離 [px] です。既定値の 0.66 m と 700 px はシミュレーションとの互換用です。実機の柱間隔、カメラ、画像解像度に合わせて設定してください。画像右方向が正です。柱がほぼ同じ奥行きにあり、カメラが正対していることを前提とします。重複判定は2つの枠が縦横の両方向で重なる場合とします。画像左右端に触れた枠や中心間隔が5 px未満の結果も無効です。

静止画像版はノード `florence2_pillar_estimator` から `estimate` オブジェクトのみを配信します。USB カメラ版の ROS 2 モードは要求駆動です（次節）。保存 JSON には既存の認識情報と `estimate` が入ります。

```json
{"valid": true, "range_m": 3.0, "offset_px": -63.0, "offset_m": -0.27}
```

認識結果が使えない場合は `{"valid": false}` を配信します。静止画像版は購読者の発見を最大5秒待ち、見つからなければ警告します。

```bash
ros2 topic echo /florence2/estimate
ros2 topic hz /florence2/estimate
ros2 topic info /florence2/estimate --verbose
```

この静止画像メッセージには撮影要求 ID がないため、単一撮影方式の mission は採用しません。両プロセスの `ROS_DOMAIN_ID` などの通信設定を一致させてください。

## 10. 停止時の要求駆動撮影

`omni_return_sim` の単一撮影方式では、USB カメラ版に `--ros` を指定すると `/florence2/capture_request` の要求を待ちます。要求後に取得した新しい画像を1枚だけ推論し、同じ `request_id` を付けて `/florence2/estimate` に応答します。ROS を使わない従来の連続認識は維持しています。静止画像版は要求には応答しません。

```bash
python florence2_pillars_camera.py --camera 0 \
  --model ./Florence2-base-ms --device cuda --ros \
  --capture-request-topic /florence2/capture_request \
  --estimate-topic /florence2/estimate \
  --pillar-spacing 0.66 --focal-length-px 700.0

ros2 launch omni_return_sim real_robot.launch.py \
  local_vision:=false estimate_topic:=/florence2/estimate \
  capture_request_topic:=/florence2/capture_request
```

要求と応答は Reliable / Volatile / Keep Last 10 の `std_msgs/msg/String` JSON です。要求には `request_id`、`purpose`、`requested_stamp_ns` が必要です。応答には同じ `request_id`、プロセス起動ごとに一意の `source_id`、`valid`、撮影できた場合は `capture_stamp_ns` と `frame_id`、および `inference_time_s` が入ります。成功時は従来の `range_m`、`offset_px`、`offset_m` も含みます。失敗時は `reason` を含みます。同じ要求 ID の再送では確定済みの結果を再送し、再推論しません。

カメラは連続取得して最新フレームを保持し、要求を受けた後に取得完了したフレームを選びます。`capture_stamp_ns` は取得直後のシステム時刻で、露光時刻ではありません。実機でカメラ内部バッファの遅延を測り、要求前の露光画像が混じらないことを確認してください。ROS 2 の `setup.bash` と仮想環境の import 確認は前節と同じです。`--interval` は要求駆動モードには適用されません。
