# Modelos ONNX (UltraFace)

Os arquivos `.onnx` não são versionados no Git. Baixe-os executando:

```bash
./scripts/download-models.sh
```

Para baixar também o modelo de maior alcance (`640×480`, útil para testar captura de sala inteira):

```bash
./scripts/download-models.sh --640
```

- `version-RFB-320.onnx` (~1,2 MB): entrada `320×240` (padrão; mais rápido na TV Box, ótimo para porta/corredor e média distância).
- `version-RFB-640.onnx` (~1,2 MB): entrada `640×480` (melhor para rostos menores ao fundo da sala; configure `--model models/version-RFB-640.onnx --model-input-width 640 --model-input-height 480`).
