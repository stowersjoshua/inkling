# Models

Inkling's own code is under the [MIT license](LICENSE). The models it uses are not part of this repository. The installer downloads them from their publishers, and each keeps its own license.

| Model | What it does | License |
| --- | --- | --- |
| [SegFormer B2 Clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes) | Finds clothes, hair and skin | [NVIDIA SegFormer license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE): **non-commercial research and evaluation only** |
| [MediaPipe Selfie Multiclass](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter) | Finds the edges of hair and faces | Apache 2.0 |
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Finds eyes, brows, noses and mouths | See Google's model card |
| [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Finds hands | See Google's model card |
| [DexiNed](https://huggingface.co/opencv/edge_detection_dexined) | Finds lines and folds | MIT |
| [Informative Drawings](https://github.com/carolineec/informative-drawings) ([ONNX version](https://huggingface.co/rocca/informative-drawings-line-art-onnx)) | Finds strands of hair | MIT (original) |

The first one is the catch. Several models with open licenses were tested in its place, but they mistook chairs for clothes and leggings for bare legs. If you know a better one, please open an issue.
