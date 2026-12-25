# Polish License Plate Recognition

A Deep Neural Networks course project at Gdańsk University of Technology. The project compares three optical character recognition (OCR) models on the task of reading Polish license plates from vehicle photographs.

The [Colab notebook](license_plates_comparison.ipynb) fine-tunes a pretrained YOLO11n detector to locate plates in full images. The detected regions are passed to one of three pretrained OCR models fine-tuned on the same data. The notebook compares CRNN, TRBA, and PARSeq and includes an interactive Gradio demo.

## Experiments

- Parse the plate boxes and text from CVAT XML annotations. Group photos by registration number before splitting to keep repeated plates in the same partition. The recorded split contains 235 training, 28 validation, and 27 test images.
- Compare learning rates, training with augmentation, and four OCR input variants (original RGB, grayscale, CLAHE, and sharpening). Track training in TensorBoard.
- Evaluate recognition on ground-truth crops and on full vehicle photographs. Report exact-match accuracy and character error rate (CER). Missed detections count as empty predictions in the end-to-end evaluation.

## Reported results

PARSeq gave the best end-to-end recognition results among the three OCR models in the project.

| Evaluation set | Exact-match accuracy | Character error rate |
| --- | ---: | ---: |
| Kaggle holdout (27 images) | 96.30% | 1.03% |
| Independently collected photos (27 images) | 66.67% | 19.67% |

YOLO11n detected a plate in 22 of the 27 external photos (81.48%). The smaller validation and test sets limit how broadly these results can be generalized. Difficult viewing conditions, missed detections, and visually similar characters contributed to the errors.

## Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select `license_plates_comparison.ipynb`.
2. Select a GPU runtime. The notebook was developed with a Colab T4 GPU.
3. Run the setup cells. The notebook prompts for a Kaggle API token if `KAGGLE_API_TOKEN` is missing, downloads the [Poland Vehicle License Plate Dataset](https://www.kaggle.com/datasets/piotrstefaskiue/poland-vehicle-license-plate-dataset) into `data/`, and checks out the pinned [PARSeq/Strhub revision](https://github.com/baudm/parseq/tree/1902db043c029a7e03a3818c616c06600af574be).
4. Mount your Google Drive when prompted and run the training and internal evaluation sections in order. Checkpoints and logs are written to `MyDrive/license_plate_results`. Use a fresh results directory for a new run, or reuse the same directory to load completed checkpoints and their accompanying metadata.
5. For the Gradio demo, run section 8 after loading the trained detector and OCR readers. PARSeq is selected by default. Launching the demo creates a temporary share link.

### External evaluation

Sections 7.4 and 7.5 require a separate `external_dataset.zip`. Skip those sections if you are running the Kaggle evaluation and demo only. To evaluate your own labelled photos, use the following archive structure:

```text
external_dataset/
├── images/
└── labels.csv
```

The CSV should contain `filename` and `text`, plus `condition` for the breakdown by image condition. The team's independently collected photos are separate from the public Kaggle dataset.

## Sources

- [Poland Vehicle License Plate Dataset](https://www.kaggle.com/datasets/piotrstefaskiue/poland-vehicle-license-plate-dataset)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [CRNN paper](https://arxiv.org/abs/1507.05717)
- [TRBA paper](https://arxiv.org/abs/1904.01906)
- [PARSeq and Strhub](https://github.com/baudm/parseq)
