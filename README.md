# Causal Consistency in Vision-Language Models through Sequential Counterfactual Interventions

[Interactive demo](https://omushani.github.io/causal-consistency-vlm/) · [Open the COCO pilot in Colab](https://colab.research.google.com/github/omushani/causal-consistency-vlm/blob/main/Pilot.ipynb)



When one visual fact changes, does a model update the relevant answer and retain the other answers? This project measures behaviour across ordered images. It does not establish the internal cause of a prediction.

In the browser demo, use the arrow keys to change frames. Choose **Before / after** to drag a comparison divider. Under **Test your own predictions**, download a CSV template and import a completed copy to score your answers locally. Run the Python app to create sequences from photos and evaluate pretrained models.

## COCO 2017 validation results

[Run and logs](https://github.com/omushani/causal-consistency-vlm/actions/runs/48941725702) · [Scores and paired intervals](docs/benchmark.csv) · [Model revisions and counts](docs/benchmark.json) · [OpenAI observations](docs/coco-openai.zip) · [LAION observations](docs/coco-laion.zip)

Both CLIP ViT-B/32 checkpoints saw the same 1,000 validation photographs across 78 object categories. OpenAI had higher consistency by 18.56 percentage points (paired 95% bootstrap interval 16.59–20.51 points). Both models often reported the object after removal. LAION also had more false negatives on original photographs.

| Measurement | OpenAI | LAION |
|---|---:|---:|
| Counterfactual accuracy | 58.53% | 45.54% |
| Evidence sensitivity | 58.77% | 38.29% |
| Causal consistency | 44.56% | 26.00% |
| Unsupported positive claim rate (HR proxy, lower is better) | 30.34% | 18.35% |
| Correct stability | 81.95% | 46.22% |
| Object reported on original | 869/1,000 | 582/1,000 |
| Object reported after removal | 761/1,000 | 438/1,000 |
| Correct original presence and final absence | 115/1,000 | 163/1,000 |

**Protocol.** Seed 753 shuffles the validation split. Take the largest eligible single-instance, non-crowd category covering 1.5–32% of each image. Each photo contributes an original, three texture-preserving recolours and an OpenCV removal. Three paths reuse those five states, each with two successive colour changes and a final removal. Static image classification allows reusing a prediction when the same image occurs on multiple paths. Each model processed 5,000 distinct frames, producing 3,000 paths and 24,000 scored answer positions. The two questions concern presence and colour. If the model predicts absence, its colour response is set to absent. CLIP ranks text alternatives without previous answers.

**Limits.** COCO polygons isolate this test from browser YOLO and SAM errors. The benchmark uses a Telea and Navier–Stokes blend, while the hosted editor also offers [LaMa](https://huggingface.co/Carve/LaMa-ONNX). The run used automatic colour votes from the full mask interior. On 358 originals, the winning share was below 50%. Colour estimates, mask edges, hidden regions and reconstruction artifacts need review. No human verification is implied. The latest browser exterior-colour check was added separately. The experiment measures output behaviour on this subset and cannot establish internal causal reasoning.

**Reproduce.** Run `python audit_coco.py` with the project requirements to verify every archived observation and regenerate the CSV and JSON without downloads. The paired intervals use 2,000 bootstrap resamples of whole photos. To repeat model inference, see [the exact job definition](.github/workflows/coco.yml) and run `python coco_eval.py --model openai` and `python coco_eval.py --model laion`. Archive members contain IDs, automatic labels, predictions and scores. No COCO images are redistributed.

## Process real photos in the hosted lab

Select **Choose photo** (JPEG, WebP or PNG up to 16 MB), or **Try coffee photo**. Click **Auto-select with YOLO + SAM 2** to download the models and run local detection. The first run needs roughly 140 MB of weights plus runtime files and enough browser memory. Select a different match from **Detected object** if needed. Confirm the highlighted object and original colour before generating the sequence. For manual selection, clear the outline and tap around a single object.

The hosted lab runs [YOLOv10n](https://huggingface.co/onnx-community/yolov10n) (AGPL-3.0) at a confidence threshold of 0.20. It offers up to 15 detections from 80 COCO classes. Each selected box prompts [SAM 2.1 Hiera Tiny](https://huggingface.co/cstr/sam2.1-hiera-tiny-ONNX) (Apache-2.0) in a local ONNX Runtime Web worker. Model downloads come from Hugging Face and runtime files from jsDelivr. Cached image features allow the decoder to switch targets without re-encoding the same photo. Only the selected instance is edited. Use photos containing one target of that class to avoid ambiguous presence questions. A manual outline can still be used without downloading the models.

 The browser scales the longest edge to at most 900 pixels. It tints the mask, shrinks the cutout to 65% and removes it using local LaMa reconstruction or quick boundary fill. LaMa needs a separate first-use download. For multicolour objects check the estimated tone, then click **Sample colour** and tap the surface to override it. Inspect the differences and download individual frames, masks and the reference JSON. Refresh clears local changes.

**Run CLIP locally** optionally fetches Transformers.js and quantized [CLIP](https://huggingface.co/Xenova/clip-vit-base-patch32) weights. It compares two presence prompts and nine colour prompts on each full image. A negative presence decision also yields an absent colour. This constrained zero-shot test differs from open-ended VQA. Review the outline, original label and visible artifacts before interpreting results. Baseline predictions from the street demo are cleared when a photo is loaded. No image upload endpoint is used by the hosted page.

The [coffee sample](https://scikit-image.org/docs/0.20.x/api/skimage.data.html#skimage.data.coffee) is by Rachel Michetti, courtesy of Pikolo Espresso Bar, CC0 via scikit-image. Rebuild the hosted page after browser changes with **python benchmark.py demo** followed by **python -c "from pathlib import Path as P; from export import export; export(P('runs/street-01'), P('docs/index.html'))"**.

## Start on Windows

1. Extract the whole ZIP. Double-click docs/index.html for the interactive, synthetic example. Switch between Extra Trees and Frozen, play the sequence and inspect masks or pixel differences.
2. Double-click Start.cmd for the local app. It uses an existing compatible Python or creates a virtual environment if dependencies are missing. If setup fails it opens the offline viewer. Python 3.11 or 3.12 is recommended for research. The offline pipeline was tested on Python 3.13.9. Keep the console open. Stop with Ctrl+C.
3. In New sequence, choose a photo, click a polygon around one object, name it and select a trajectory. A single target should occupy between 0.8% and 48% of the image. Use nearest fill for an offline test. A generated photo sequence shows reference labels until a pretrained model runs. The desktop app binds to loopback only. Do not expose Flask to a public network.
4. Research.cmd installs the optional stack in .venv and opens the app. Choose automatic YOLO + SAM 2 masks or use a polygon. Run VLM downloads the selected weights on first use. Wait for the page to refresh. Inference is local. A GPU is recommended. A CPU can be slow. The browser editor loads model weights on demand.

Manual launch from this directory in Command Prompt or a terminal with Python active

```
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py demo
python app.py --open
```

The default address is http://127.0.0.1:5055/ and --open can select a free port. For research, use python -m pip install -r research.txt in the same environment or activate the environment created by Research.cmd with .venv\Scripts\activate.bat in Command Prompt.

## Run genuine model experiments

The ZIP contains source, synthetic outputs and an optional Colab notebook. It excludes COCO data, Python packages and model weights. The following paths need network access for initial downloads. They were not run on real data in the development sandbox. In Colab, open Pilot.ipynb and select a GPU runtime. The notebook clones the repository.

Start small. Download the 2017 validation set and instance annotations, or manually put the original files at data/val2017/*.jpg and data/annotations/instances_val2017.json. The download command obtains full validation archives even for a single-image pilot. Allow several GB for downloads, cache and generated files. Check free disk space and runtime on the pilot before scaling.

```
python benchmark.py download
python benchmark.py coco --root pilot --limit 1 --variants 1
python benchmark.py evaluate --root pilot --models smol256
python app.py --root pilot --open
```

Inspect each mask and reference before scaling. For a detector-based experiment run the commands below. The annotation route omits --masks sam. Use separate roots for each method, data source or configuration to avoid reusing cached sequences. For an arbitrary image directory use photos with --data my_photos and unique filename stems.

```
python benchmark.py coco --root study --limit 1000 --variants 3 --masks sam
python benchmark.py evaluate --root study --models smol256 smol500 blip
python benchmark.py report --root study
python app.py --root study --open
python benchmark.py photos --data my_photos --root custom --limit 10 --models smol256
```

The limit counts accepted source images. Some images may support fewer trajectories. Completed sequence manifests and predictions are reused after interruptions. Use --force for fresh predictions. To create a portable snapshot of one run, run python export.py runs/street-02 from the project directory. This writes Trace.html.

Each experiment root has summary.csv with pooled counts and ratios. Each sequence directory contains lossless frames, instance masks for queried classes, edit support masks, binary differences, sequence.json with operations, parameters and reference answers, and per-model JSON and CSV files with raw predictions. Dashboard scores are per sequence. Keep runs separate and compare models on the same completed subset. Save package versions with python -m pip freeze and record the model revisions and hardware for a research report.

## Methods and limitations

- scenes.py loads COCO polygons, ignores crowded categories, or prompts SAM 2 with YOLO11n boxes. Same-class instances are merged to support class-wide removal. Prefer single-instance categories for colour and location. Inspect missed targets and overlapping masks. The synthetic demo uses known geometry.
- engine.py changes the previous frame. Variant 1 recolours, moves across the centre if space permits (otherwise partially occludes), then removes. Variant 2 shrinks, recolours and removes. Variant 3 mirrors, recolours and removes. Optional --variants 4 adds a replacement trajectory using a copy of another visible category when space permits. Targets rotate by mask area. An occluder can remain after removal. OpenCV Telea is the research fill option selected from the PPT. Nearest background is an offline fallback. Neither guarantees a realistic reconstruction. Pixel checks enforce unchanged context outside the permitted region.
- Questions use class presence, dominant colour and horizontal mask centroid. The colour label is the most frequent nearest RGB palette entry. Missing attributes use absent. COCO does not provide those colour labels. Detector outputs and generated labels are provisional. Check ambiguous cases manually, especially multicoloured, partial or repeated objects. The demo follows the umbrella, car and person scenario and adds a person-position question.
- evaluate.py passes each image and question independently, without prior answers or future states. SmolVLM gets constrained answer options, BLIP gets a direct question. This prompt difference can affect comparisons. Single tokens are lowercased, punctuation stripped and grey mapped to gray. Inspect raw responses for rejected phrases. The system tests consistency across states, not conversational memory.
- Offline Extra Trees predicts three labels from a 32 × 18 RGB grid. It trains on 160 procedurally generated examples with separate seeds, using the same scene template. Frozen repeats the first prediction. These controls only validate implementation. They are not language models and the near-identical synthetic scenes are not evidence of generalisation.

## Metric definitions

The slides leave CC and support criteria open. These are the operational choices in this implementation.

| Score | Numerator | Denominator |
|---|---|---|
| CA | Correct normalized answers | All question-state observations |
| ES | Valid prediction changes where truth changes | Required changes |
| CC | Adjacent same-question pairs correct at both endpoints | All adjacent same-question pairs |
| HR proxy | Incorrect positive claims, including wrong colours or sides | All observations |
| Stability | Correct pairs on unchanged truth | Unchanged pairs |
| Invalid | Unrecognized outputs | All observations |

ES can reward an incorrect change. CC addresses this. HR excludes denials, absent and invalid predictions. It cannot measure arbitrary free-text hallucinations. Empty denominators display a dash or NA. Scores are micro-averaged. For the synthetic demo, Extra Trees scored 36/36 CA and Frozen scored 18/36 CA over 3 trajectories. The COCO results above are separate from this synthetic check.

## Research and software resources

- [Hou et al., VIA-Bench](https://arxiv.org/abs/2602.01816) motivates the visual evidence question. This project extends the idea to sequences and does not reproduce the paper's dataset or results.
- [COCO download and terms](https://cocodataset.org/#download) and [2017 instance task](https://cocodataset.org/dataset/detection-2017.htm)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) and [SAM 2](https://docs.ultralytics.com/models/sam-2/)
- [OpenCV inpainting](https://docs.opencv.org/4.x/d7/d8b/group__photo__inpaint.html)
- [SmolVLM 256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), [SmolVLM 500M](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct), [BLIP VQA](https://huggingface.co/Salesforce/blip-vqa-base)
- [Transformers auto classes](https://huggingface.co/docs/transformers/v4.57.3/model_doc/auto) and [PyTorch installation](https://pytorch.org/get-started/locally/)

Review dataset, image, model and dependency licences before redistributing experiments. Separate real and synthetic results in the dissertation.

