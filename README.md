# Gesture-Media-Control-CNN-ML


An advanced, touchless Human-Computer Interaction application designed to translate real-time hand gestures captured via a standard webcam into automated multimedia playback commands.

By utilizing a custom Convolutional Neural Network built on TensorFlow/Keras, this system eliminates the need for physical peripherals like keyboards, mice, or handheld remotes, introducing an intuitive, hands-free media navigation experience.

---

## 💡 The Core Idea & Workflow

Traditional media interfaces demand physical contact. This project introduces a computer vision alternative that streams live webcam frames, extracts structural hand configurations, and passes them to a deep learning model to automate key video playback functions.

### How It Works:

1. **Frame Capture:** A standard webcam captures continuous video frames at runtime.
2. **Preprocessing Pipeline:** Frames are downsampled to 64x64 pixels and converted into single-channel grayscale arrays.
3. **Tensor Inference Layer:** The trained CNN evaluates the structural geometric features of the hand.
4. **Action Execution:** The predicted class triggers a corresponding operating system command or media event macro (Play/Pause, Volume Control, Seeking, or Closing) while filtering out unintended movements.

---

## 📂 Repository Structure

The layout of the project workspace is structured as follows:

```text
Gesture-Media-Control-CNN-ML/

├── results/                          # Stored evaluation text files, logs, and session notes
├── src/                              
│   └── dataset_loader.py             # Graph-level image ingestion and translation logic
│
├── main.py                           # Application entry point for training and runtime execution
├── .gitignore                        # Instructs Git to ignore massive datasets and cache files
├── requirements.txt                  # Python runtime dependencies list
└── README.md                         # Detailed system documentation

```

---

## 📊 Dataset Architecture & Processing Strategy
Dataset for training is collected from kaggle.

### Smart Mapping & Noise Elimination

The raw data consists of images spread across 10 structural gesture folders on disk (labeled `0, 1, 2, 3, 4, 5, 6, 7, 8, 14`). Instead of letting arbitrary system labels cause data leakage or network failure, the data ingestion pipeline streams all 10 sources and dynamically maps them on the fly into 6 core functional target classes:

* **Folder 0** → `Stop / Play-Pause`
* **Folder 1** → `Increase Volume`
* **Folder 2** → `Decrease Volume`
* **Folder 3** → `Seek 10s Forward/Backward`
* **Folder 5** → `Close Video / App`
* **Folders 4, 6, 7, 8, 14** → `Normal` (Passive Background Noise)

> 💡 **Why use intentional noise?** Folders 4, 6, 7, 8, and 14 act as an intentional "garbage class." Grouping idle positions, partial configurations, and random movements into a single passive `Normal` state ensures the live system remains stable and prevents accidental activations when the user merely moves their hand naturally in front of the camera.

### The Grayscale Mandate

All input frames are intentionally processed as Grayscale:

* **Universality:** Stripping color data removes skin tone variance entirely, producing an unbiased model that functions accurately for all users.
* **Environmental Stability:** Grayscale minimizes the system's sensitivity to ambient lighting modifications, room colors, shadows, and varying webcam white-balances.
* **Speed:** Reduces the input tensor depth from 3 channels (RGB) to 1 channel, significantly lowering computational overhead and boosting execution speed during real-time loops.

---

## 🛠️ Neural Network Architecture

The model utilizes a custom, deeply cross-validated Convolutional Neural Network architecture engineered specifically for low-latency image categorization:

```text
[Input Matrix: 64x64x1] 
         │
 [Data Augmentation]  ──► (Random Rotation, Zoom, and Translation layers)
         │
   [Rescaling]        ──► (Normalizes pixel matrices from [0-255] to [0-1])
         │
  [Conv Block 1]      ──► (32 Filters, 3x3 Convolution -> Batch Normalization -> MaxPooling)
         │
  [Conv Block 2]      ──► (64 Filters, 3x3 Convolution -> Batch Normalization -> MaxPooling)
         │
  [Conv Block 3]      ──► (128 Filters, 3x3 Convolution -> Batch Normalization -> MaxPooling)
         │
  [Conv Block 4]      ──► (256 Filters, 3x3 Convolution -> Batch Normalization -> MaxPooling)
         │
   [Flatten]          ──► (Transforms 2D spatial feature maps into a 1D vector)
         │
    [Dense]           ──► (256 Neurons, ReLU activation)
         │
   [Dropout]          ──► (50% regularization rate to aggressively combat overfitting)
         │
    [Output]          ──► (6 Nodes, Softmax activation corresponding to functional classes)
```

---

## Training the Model

To start the tensor pipeline, construct the mapping graph, and train the network, run:

```bash
python main.py

```

---
