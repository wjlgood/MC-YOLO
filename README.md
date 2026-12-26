# MC-YOLO: A Lightweight Insulator Defect Detection Model Based on an Improved YOLOv8

**Author:** Wang Junlian (`@wjlgood`)  
**Affiliation:** Kunming University  
**Contact:** https://github.com/wjlgood


## 🚀 Project overview
This repository contains an improved YOLOv8 implementation optimized for UAV-based insulator defect detection.
Key improvements:
- MobileNetV3 as lightweight backbone for lower FLOPs and faster inference.
- Added attention modules (CBAM) to enhance feature representation.
- Replaced the original loss function with **WiouV3** to enhance bounding box regression and overall detection precision.
- Preserved feature fusion capability to maintain detection performance for both large and small targets.
- Dataset: 3000+ UAV-captured insulator images with complex backgrounds.

## Key Results

According to the published study, the proposed modifications achieve the following improvements:

- The number of model parameters is reduced to **21.3%** of the original YOLOv8 model.
- GFLOPs are reduced to **20%** of the original model.
- CBAM improves detection accuracy by **1.2 percentage points**.
- WIoU v3 further improves detection accuracy by **1.4 percentage points**.

These results demonstrate the potential of MC-YOLO for lightweight insulator defect detection.

## 📜 Acknowledgements 
This project is based on the [Ultralytics YOLOv8 official repository](https://github.com/ultralytics/ultralytics).

## 📁 Repository structure


```text
MC-YOLO/
├── ultralytics/             # YOLOv8-based implementation
├── runs/
│   └── detect/
│       └── train/           # Training outputs and experiment results
├── tests/                   # Test-related files
├── datesetfenli.py          # Dataset splitting script
├── formattransformation.py  # Data format conversion
├── picture-test.py          # Image testing script
├── test.py                  # Model training script
├── TopkRouting.py           # Routing-related module
├── yolo-insulator.yaml      # Model configuration
├── pyproject.toml           # Project configuration
├── LICENSE
└── README.md
```

## Paper

**MC-YOLO: A Lightweight Insulator Defect Detection Model Based on an Improved YOLOv8**

Junlian Wang, Zhixiong Li, Jinquan Yang, Hongbing Ren, Wenchao Pan, Yang Feng, Lei Xiong, Chune Li, and Yigong Zhang.

*EAI Endorsed Transactions on Energy Web*, Volume 13, 2026.

- [Publisher's Article Page](https://publications.eai.eu/index.php/ew/article/view/13841)
- [DOI: 10.4108/ew.13841](https://doi.org/10.4108/ew.13841)

### BibTeX

```bibtex
@article{wang2026mcyolo,
  title={MC-YOLO: A Lightweight Insulator Defect Detection Model Based on an Improved YOLOv8},
  author={Wang, Junlian and Li, Zhixiong and Yang, Jinquan and Ren, Hongbing and Pan, Wenchao and Feng, Yang and Xiong, Lei and Li, Chune and Zhang, Yigong},
  journal={EAI Endorsed Transactions on Energy Web},
  volume={13},
  year={2026},
  doi={10.4108/ew.13841}
}
```


## License

Please refer to the repository's `LICENSE` file for the software licensing terms. Third-party components remain subject to their respective licenses.
