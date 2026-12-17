# MobileNetV2

Источник весов — [ONNX Model Zoo, MobileNetV2 Opset 12](https://huggingface.co/onnxmodelzoo/mobilenetv2-12), лицензия [Apache 2.0](Apache-2.0.txt).

В `mobilenetv2-features.onnx` сохранена часть исходной сети до выхода GlobalAveragePool. Последний классификационный слой ImageNet отключён. Веса свёрточных слоёв сохранены без изменений.

# DINOv2

Модель `dinov2-small.onnx` использует веса [DINOv2 Small от Meta](https://huggingface.co/facebook/dinov2-small), лицензия [Apache 2.0](Apache-2.0.txt). В проект включена [ONNX-конвертация Xenova](https://huggingface.co/Xenova/dinov2-small).

# U²-NetP

Сегментация использует [U²-NetP](https://github.com/xuebinqin/U-2-Net) под [Apache 2.0](Apache-2.0.txt). [ONNX для rembg](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) и [зеркало](https://huggingface.co/edgetools/u2netp). SHA-256 файла u2netp.onnx равен 309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8.
