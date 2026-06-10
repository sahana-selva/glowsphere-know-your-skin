# GlowSphere - Know Your Skin

A deep learning web application that classifies human skin type from a facial image and provides personalised skincare guidance. Upload a photo, and the app tells you whether your skin is Dry, Normal, or Oily — along with the characteristics, causes, and care tips specific to that skin type.

---

## Table of Contents

- [Problem Statement & Solution](#problem-statement--solution)
- [System Architecture & Approach](#system-architecture--approach)
- [Database Design](#database-design)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Execution Modes & Execution Outputs](#execution-modes--execution-outputs)
- [Project Structure](#project-structure)
- [Contact](#contact)

---

## Problem Statement & Solution

### The Problem

Most people do not know their actual skin type, which leads them to pick the wrong skincare products. Using a moisturiser meant for oily skin on dry skin, or applying heavy creams on already greasy pores, causes more harm than good. Figuring out skin type typically requires visiting a dermatologist or spending time on trial-and-error with products — both of which are inconvenient and expensive for the average person.

### Our Solution & Approach

GlowSphere removes that guesswork. The application uses a PyTorch-based deep learning model trained with transfer learning to analyse a facial image and classify the skin type as Dry, Normal, or Oily. Once classified, the app immediately surfaces the characteristics of that skin type, explains why it behaves the way it does, and gives practical care tips — all within a clean browser-based interface powered by Streamlit. No dermatology appointment needed, no signup, no wait.

---

## System Architecture & Approach

The application follows a straightforward single-file architecture suited for a lightweight inference tool.

```
User uploads image via browser (Streamlit UI)
        |
        v
Image is preprocessed (Resize to 224x224, converted to Tensor)
        |
        v
Pre-trained PyTorch model (best_model.pth) runs inference
        |
        v
Predicted class index mapped to label: Dry / Normal / Oily
        |
        v
Skin info dictionary returns characteristics, causes, and care tips
        |
        v
Results displayed in the Streamlit interface
```

**Model approach:** Transfer learning was applied on a custom dataset of skin type images. The model was trained offline and the final best-performing checkpoint was saved as `best_model.pth`. At inference time, the saved model is loaded via `torch.load()` with CPU mapping so the app runs without requiring a GPU.

**Preprocessing pipeline:** Every uploaded image is converted to RGB, resized to 224x224 pixels, and converted to a PyTorch tensor before being passed to the model. This mirrors the preprocessing used during training.

**Deployment:** The entire application runs in the browser using Streamlit. There is no separate backend server or database — inference is in-process, making it simple to run locally or deploy on Streamlit Cloud.

---

## Database Design

This project does not use a relational or persistent database. All data is handled in-memory at runtime. The structured information that drives the application's output is defined directly in `app.py` as Python dictionaries.

### Entity-Relationship Diagram (ERD)

Since there is no external database, the logical data model is as follows:

```
+------------------+         +--------------------------+
|   Prediction     |         |   SkinInfo               |
+------------------+         +--------------------------+
| label (PK)       |-------->| label (FK)               |
| index: int       |         | characteristics: string  |
+------------------+         | causes: string           |
                             | care_tips: string        |
                             +--------------------------+
```

The `label_index` dictionary maps the model's integer output (0, 1, 2) to a human-readable skin type label. The `skin_info` dictionary maps each label to its corresponding descriptive content.

### Data Dictionary / Schema Highlight

| Field            | Type          | Description                                                      |
|------------------|---------------|------------------------------------------------------------------|
| `label_index`    | `dict[int, str]` | Maps model output index to skin type label (0: Dry, 1: Normal, 2: Oily) |
| `skin_info`      | `dict[str, list]` | Maps each skin type label to a list of three informational strings: characteristics, causes, and care tips |
| `uploaded_file`  | `UploadedFile` | The image file provided by the user through the Streamlit file uploader |
| `input_tensor`   | `torch.Tensor` | Preprocessed image tensor of shape `[1, 3, 224, 224]` passed to the model |
| `predicted_class`| `int`         | Index output from `argmax` of the model's raw output             |
| `predicted_label`| `str`         | Human-readable skin type derived from `label_index`              |

---

## Features

- Upload any JPG, JPEG, or PNG facial image and receive an instant skin type prediction.
- Three classification categories: Dry, Normal, and Oily.
- For each predicted skin type, the app displays: what it feels and looks like (characteristics), why it occurs (causes), and what to do about it (care tips).
- Model is cached using `@st.cache_resource` so it loads only once per session, keeping the app fast.
- Runs entirely in the browser via Streamlit — no external API calls, no cloud inference.
- The model operates on CPU, so no GPU is required to run the app.

---

## Tech Stack

| Layer              | Technology                        |
|--------------------|-----------------------------------|
| Deep Learning      | PyTorch 2.0.1                     |
| Computer Vision    | TorchVision 0.15.2                |
| Image Processing   | Pillow (PIL) 9.5.0                |
| Web UI             | Streamlit 1.24.0                  |
| Language           | Python 3.x                        |
| Model Format       | PyTorch checkpoint (.pth)         |

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- pip

It is recommended to use a virtual environment to keep dependencies isolated.

### Installation

1. Clone the repository:

```bash
git clone https://github.com/sahana-selva/glowsphere-know-your-skin.git
cd glowsphere-know-your-skin
```

2. (Optional but recommended) Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

3. Install all dependencies:

```bash
pip install -r requirements.txt
```

4. Make sure `best_model.pth` is present in the root directory of the project. This file is the trained model checkpoint and is required for the app to run.

5. Launch the Streamlit app:

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`.

---

## Execution Modes & Execution Outputs

### Sample / Quick Run

This is the standard way to run the app. Once Streamlit launches, you will see the title "Skin Type Classification App" and a file uploader widget.

Steps:
1. Run `streamlit run app.py`
2. Click "Browse files" or drag and drop an image (JPG/PNG/JPEG)
3. The app displays the uploaded image and immediately below it shows the predicted skin type label (e.g., "Predicted Class: Oily Skin")
4. Three lines of information follow: characteristics of that skin type, what causes it, and how to care for it

**Example output for an Oily skin prediction:**

```
Predicted Class: Oily Skin

Characteristics: Greasy appearance, enlarged pores, prone to acne.
Causes: Overactive sebaceous glands, genetics, hormonal changes.
Care Tips: Use oil-free cleansers, apply non-comedogenic moisturizers, and use clay masks for oil control.
```

**Example output for a Dry skin prediction:**

```
Predicted Class: Dry Skin

Characteristics: Feels tight, rough, or flaky. Can appear dull.
Causes: Low humidity, harsh soaps, hot showers, dehydration.
Care Tips: Use a gentle hydrating cleanser, apply moisturizer with hyaluronic acid, avoid alcohol-based skincare, and use a humidifier.
```

**Example output for a Normal skin prediction:**

```
Predicted Class: Normal Skin

Characteristics: Balanced hydration, smooth texture, few blemishes.
Causes: Well-maintained oil production and hydration.
Care Tips: Maintain a healthy skincare routine with mild cleansers, lightweight moisturizers, and sunscreen.
```

> Note: This project does not generate CSV reports or image output files as part of its execution. All output is displayed live within the Streamlit interface.

### Full Run

The full run is the same as the quick run. Since this is a single-script application with no training pipeline included in the repository, there is no separate training mode. The model training was done separately, and the resulting checkpoint `best_model.pth` is committed directly to the repository for inference use.

If you wish to retrain the model:
- Collect a labelled dataset of skin type images organised into three folders: `Dry/`, `Normal/`, `Oily/`
- Use a transfer learning approach (e.g., fine-tune a ResNet or MobileNet) with `torchvision.transforms` using `Resize((224, 224))` and `ToTensor()`
- Save the best checkpoint using `torch.save(model, "best_model.pth")`
- Replace the existing `best_model.pth` in the repo root

---

## Project Structure

```
glowsphere-know-your-skin/
|
|-- app.py                  # Main Streamlit application — model loading, preprocessing, UI, and output
|-- best_model.pth          # Trained PyTorch model checkpoint (used for inference)
|-- requirements.txt        # Python dependency list with pinned versions
|-- README.md               # Project documentation (this file)
|-- .gitignore              # Files and directories excluded from version control
|-- LICENSE                 # MIT License
```

---

## Contact

If you have any questions or feedback, feel free to reach out.

- Sahana — [@sahana-selva](https://github.com/sahana-selva)

