# OCR Neural Network — From Scratch in C

A **from-scratch Optical Character Recognition (OCR) neural network** implemented entirely in **C**, designed to recognize **handwritten digits from the MNIST dataset**.  
This project does **not** rely on any external **AI / ML libraries**, focusing instead on a deep, low-level understanding of neural network fundamentals.

##  Overview

This project implements a **multilayer feedforward neural network** capable of classifying handwritten digits (0–9).  
All core components — including matrix operations, activation functions, forward propagation, backpropagation, and weight updates — are implemented manually in C.

The goal of this project is to explore how neural networks work **under the hood**, emphasizing performance, numerical computation, and systems-level control rather than high-level abstractions.

##  Features

- Handwritten digit recognition using the **MNIST dataset**
- Multilayer neural network architecture
- **ReLU activation** in hidden layers
- **Softmax output layer** for multi-class classification
- Manual implementation of:
  - Forward propagation
  - Backpropagation
  - Loss computation
  - Gradient-based weight updates
- No external machine learning or AI libraries
- Written entirely in **C**

##  Technical Highlights

- Low-level neural network implementation in C
- Custom matrix and vector operations
- Numerical computation and optimization
- Clear separation of training and inference logic
- Emphasis on performance and memory awareness
- Demonstrates strong understanding of ML fundamentals without frameworks

##  Dataset

- **MNIST Handwritten Digit Dataset**
- Images normalized and processed for neural network input
- Multi-class digit prediction (0–9)

##  Requirements

- C compiler (GCC or Clang)
- Standard C libraries
- MNIST dataset (download separately)

No external ML frameworks or libraries are required.

##  Build & Run

### Clone the repository
```bash
git clone https://github.com/Nora-HIki/OCR-nerual-network.git
cd OCR-nerual-network
````

### Compile

```bash
gcc ann.c -o neural -lm
```

> Compilation flags may vary depending on your system and project structure.

### Run

```bash
./neural
```

##  Project Structure

```
OCR-nerual-network/
├── ann.c                     # Neural network implementation
├── train-images-idx3-ubyte   # Image Dataset (MNIST)
├── train-labels-idx1-ubyte   # Labels 
├── README.md                 # Project documentation
├── LICENSE                   # MIT license
```

##  Possible Improvements

* Accuracy and performance optimizations
* Support for configurable network depth
* Model serialization (save/load trained weights)
* Batch training and learning rate scheduling
* Visualization of predictions
