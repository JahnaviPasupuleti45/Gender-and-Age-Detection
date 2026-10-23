# Gender and Age Detection

**Detects faces in an image or webcam feed and predicts each person's gender and age range, using pretrained deep-learning models in OpenCV.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-DNN-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> **Credit:** This project is based on [smahesh29/Gender-and-Age-Detection](https://github.com/smahesh29/Gender-and-Age-Detection) by Mahesh Sawant. The age and gender models were trained by [Gil Levi and Tal Hassner](https://talhassner.github.io/home/projects/Adience/Adience-data.html) on the Adience dataset. I used it to learn how CNN inference pipelines work in OpenCV, and changed the script so it only prints a prediction when it changes.

<p align="center">
  <img src="Example/Detecting age and gender man1.png" width="45%" />
  <img src="Example/Detecting age and gender girl1.png" width="45%" />
</p>

## How it works

```
Image / webcam frame
      │
      ▼
Face detector (OpenCV DNN, SSD)  ──►  face boxes with confidence > 0.7
      │
      ▼  crop each face (+20 px padding), resize to 227×227, subtract mean
      │
      ├──►  Gender CNN (Caffe)  ──►  Male / Female
      └──►  Age CNN (Caffe)     ──►  one of 8 age ranges
      │
      ▼
Boxes and labels drawn on the frame
```

- **Age is treated as classification, not regression.** Guessing an exact age from one photo is unreliable (lighting, makeup, pose), so the model predicts one of 8 ranges: 0–2, 4–6, 8–12, 15–20, 25–32, 38–43, 48–53, 60–100.
- **Dataset:** [Adience](https://www.kaggle.com/ttungl/adience-benchmark-gender-and-age-classification): 26,580 Flickr photos of 2,284 people taken in real-world conditions.

## Model files

| File | What it is |
|---|---|
| `opencv_face_detector.pbtxt`, `opencv_face_detector_uint8.pb` | Face detector (TensorFlow graph) |
| `age_deploy.prototxt`, `age_net.caffemodel` | Age network definition and weights (Caffe) |
| `gender_deploy.prototxt`, `gender_net.caffemodel` | Gender network definition and weights (Caffe) |

## Getting started

```bash
git clone https://github.com/JahnaviPasupuleti45/Gender-and-Age-Detection.git
cd Gender-and-Age-Detection
pip install opencv-python
```

**On an image** (the image must be in the project folder):

```bash
python detect.py --image man1.jpg
```

**From your webcam:**

```bash
python detect.py
```

Press any key in the image window, or `Ctrl + C` in the terminal, to stop.

## Example output

```
> python detect.py --image girl1.jpg
Gender: Female, Age: 25-32 years

> python detect.py --image kid1.jpg
Gender: Male, Age: 4-6 years

> python detect.py --image man1.jpg
Gender: Male, Age: 38-43 years
```

More results are in the [`Example/`](Example) folder.

## Limitations

- Predictions are approximate, especially for faces that are side-on, poorly lit or partly covered.
- The Adience dataset is not balanced across all demographics, so accuracy varies between groups.

## Ideas for improvement

- [ ] Fine-tune a modern CNN (e.g. MobileNet in TensorFlow/Keras) on Adience and compare accuracy
- [ ] Report accuracy on a held-out test set
- [ ] Wrap the model in a small web app (Streamlit or Flask)

---

Sample images were downloaded from the web for educational use only. Open an issue if you want one removed.
