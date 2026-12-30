# FaceRecognition TV Box Client (Rust CLI)

Cliente **headless/CLI** ultraleve em Rust projetado para rodar em **TV Boxes com Armbian (Linux ARM)** e webcam USB, sem Python, OpenCV, `dlib` ou interface gráfica.

## Como funciona

1. Captura frames da webcam USB via V4L2 (`/dev/video0`, preferindo MJPEG com fallback automático para YUYV e reconexão com backoff `2s → 30s` se a USB cair).
2. Filtra frames sem movimento (com verificação periódica a cada `5s` para não perder pessoas sentadas).
3. Roda um detector facial leve **UltraFace ONNX** em Rust puro (`tract-onnx`, modelo ~1,2 MB).
4. Rastreia cada rosto individualmente (IoU/centroide, sem cooldown global), filtra rostos pequenos ou borrados (variância do Laplaciano) e recorta com **35% de margem** em JPEG (~10–20 KB).
5. Envia os recortes de forma assíncrona via HTTPS (`Authorization: Bearer <API_KEY>`) para o `faceRecognition-server`, usando fila limitada (capacidade 12, descartando o mais antigo se a internet cair).

## Preparando o modelo ONNX

```bash
./scripts/download-models.sh
# Opcional: para salas amplas (rostos menores/mais distantes):
./scripts/download-models.sh --640
```

## Compilando

### Local (x86_64 para testes)

```bash
cargo test
cargo build --release
```

### Cross-compilação estática (`musl`) para Armbian

Descubra a arquitetura da sua TV Box rodando `uname -m` no Armbian (`aarch64` → `arm64`, `armv7l` → `armv7`):

```bash
./scripts/build-armbian.sh aarch64
# ou: ./scripts/build-armbian.sh armv7
```

O binário estático será gerado em `dist/face-recognition-client-arm64` (ou `-armv7`), sem dependência de versão de `glibc`.

## Calibrando o posicionamento da webcam na sala

Antes de ligar o serviço em definitivo, rode o modo diagnóstico na TV Box para verificar resolução negociada, FPS, tamanho de rosto e nitidez real da webcam:

```bash
./face-recognition-client --test-camera --device /dev/video0 --model models/version-RFB-320.onnx
```

Para testar o modelo de maior alcance em sala ampla:

```bash
./face-recognition-client --test-camera \
  --width 1280 --height 720 \
  --model models/version-RFB-640.onnx \
  --model-input-width 640 --model-input-height 480
```

## Instalação como serviço `systemd` no Armbian

```bash
sudo useradd --system --no-create-home --groups video facerec
sudo mkdir -p /opt/face-recognition/models /etc/face-recognition
sudo cp dist/face-recognition-client-arm64 /opt/face-recognition/face-recognition-client
sudo cp models/version-RFB-320.onnx /opt/face-recognition/models/
sudo cp .env.example /etc/face-recognition/client.env
sudo nano /etc/face-recognition/client.env   # preencha SERVER_URL, API_KEY e ROOM
sudo cp deploy/face-recognition.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now face-recognition
journalctl -u face-recognition -f
```
