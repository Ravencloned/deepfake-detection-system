# Deepfake Detection System

Flask app that labels an uploaded video `REAL` or `FAKE`. The classifier in `server.py` is a ResNeXt-50 backbone, an LSTM over frame features, and a 2-class linear head. The prebuilt React bundle in `static/react/` is the upload page. It reads the label from the HTML the server renders.

`model/df_model.pt` and `templates/index.html` are not in this repository. A fresh clone stops when inference loads the weights or when a route calls `render_template`. This tree has no training script and no accuracy figures.

## Architecture

`POST /Detect` reads a multipart field named `video`, saves it under `Uploaded_Files/`, and calls `detectFakeVideo`. OpenCV walks the file from the first frame and keeps up to 20 frames. Each frame is cropped to the first face from `face_recognition` when that list is non-empty; otherwise the full frame is kept. Frames are resized to 112×112 and normalized with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.

The batch is shaped `(1, seq, 3, 112, 112)` and runs on CPU:

1. **Backbone.** `resnext50_32x4d(pretrained=True)` with the last two children removed, then `AdaptiveAvgPool2d(1)`, so each frame becomes a 2048-d vector. Construction requests ImageNet weights; `load_state_dict` then loads `model/df_model.pt` on top (`map_location` CPU).
2. **Sequence.** One unidirectional LSTM layer (`input 2048`, `hidden 2048`). The forward pass keeps the last timestep.
3. **Head.** Dropout 0.4 and `Linear(2048, 2)`. `model.eval()` runs first, so dropout is inactive. Softmax is applied outside the module. Class `1` is `REAL` and class `0` is `FAKE`. Confidence is the chosen class probability times 100.

The handler deletes the uploaded file and renders `templates/index.html`. The template variable `data` is a JSON string with `output` (`REAL` or `FAKE`) and `confidence` (chosen-class probability times 100). The response body is that HTML page. `jsonify` is imported in `server.py` and unused. `GET /` and `GET /Detect` render the same template.

The React bundle’s public path is `/static/react/`, which matches Flask’s default static folder. Client routes are `/` and `/Detect`. The detect form posts the file to the current page. On `window` load the bundle parses `window.data` (after replacing `&#34;` with quotes) and displays `output` and `confidence`. The page that would set `window.data` and mount `#root` is the missing template. The commented `.cuda()` lines in `server.py` are not the path that runs.

```mermaid
flowchart TD
  form["POST /Detect, field video"] --> save["Uploaded_Files/"]
  save --> frames["OpenCV, up to 20 frames"]
  frames --> face["Crop first face, else full frame"]
  face --> prep["112x112, ImageNet normalize"]
  prep --> cnn["ResNeXt-50 to 2048-d"]
  cnn --> lstm["LSTM, last step"]
  lstm --> head["Linear 2-class, softmax"]
  head --> drop["Delete the upload"]
  drop --> page["Render index.html with output and confidence"]
```

### `backend/inference.py`

`server.py` does not call this module. Importing it loads `Model` from `backend.model`, and `backend/model.py` is not in the repository, so the import fails on this tree.

`detect_fake_video` uses the same 20-frame, 112×112 preprocessing and the same class indexes. Face cropping runs only when `face_recognition` imports. If `model/df_model.pt` is missing, `load_model` returns `None` and the function skips the network: it picks `REAL` or `FAKE` at random and a random confidence between 60 and 95.

## Setup

From the repository root:

```bash
pip install -r requirements.txt
python server.py
```

The app listens on `http://127.0.0.1:3000`. The `face-recognition` package needs dlib installed.

A detection request also needs:

- `model/df_model.pt`, a state dict for `Model(2)`
- `templates/index.html`, the template passed to `render_template`, with a `#root` element and `window.data` set to the `data` string
- `Uploaded_Files/`, created beforehand; the save call does not create that directory

## Usage

With those files present, open `http://127.0.0.1:3000/Detect` and submit a video, or post the file directly:

```bash
curl -F "video=@clip.mp4" http://127.0.0.1:3000/Detect
```

The response is rendered HTML. The template variable `data` is the JSON string with `output` and `confidence` described above.

## Layout

| Path | Role |
| --- | --- |
| `server.py` | Flask routes, model class, and the inference `/Detect` runs |
| `backend/inference.py` | Separate helper. Random label when the weight file is absent |
| `static/react/` | Prebuilt React UI |
| `requirements.txt` | Python dependencies |
| `upload` | Empty file. Uploads are written to `Uploaded_Files/`, which is not in the tree |
