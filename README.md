## Motivation

This project compares **Recurrent Neural Networks (RNNs)** and **Transformers** on two algorithmic sequence learning tasks: **Modular Addition** and **Palindrome Recognition**.

The experiments are designed to highlight how different neural architectures are better suited to different types of reasoning.

### Why RNNs for Modular Addition?

Modular addition is primarily a **local sequential computation**. The output depends on combining the input operands according to a fixed arithmetic rule, without requiring the model to capture long-range relationships across the sequence. Since RNNs process tokens sequentially and naturally maintain a compact hidden representation of the computation, they are well suited for this task.

In contrast, the self-attention mechanism of Transformers computes interactions between every pair of input tokens. For modular addition, many of these pairwise interactions are unnecessary and may even introduce noise by encouraging the model to attend to relationships that are irrelevant to the underlying arithmetic operation. As a result, the additional complexity of self-attention does not necessarily provide an advantage for this task.

### Why Transformers for Palindrome Recognition?

Palindrome recognition fundamentally requires comparing elements that may be **far apart** in the input sequence. The first token must be matched with the last, the second with the second-last, and so on. These long-range dependencies become increasingly difficult for standard RNNs as sequence length grows, since information must be propagated through many recurrent steps.

Transformers address this challenge through **self-attention**, allowing every token to directly attend to every other token regardless of their distance in the sequence. This makes learning symmetric relationships significantly easier and enables better performance on palindrome recognition.

Overall, this project demonstrates how the inductive biases of different neural architectures influence their performance on algorithmic reasoning tasks. Rather than one model being universally superior, the suitability of an architecture depends on the structural properties of the problem being solved.

# Comparing Recurrent Neural Networks and Transformers on Algorithmic Tasks

This project investigates the ability of **Recurrent Neural Networks (RNNs)** and **Transformer architectures** to learn algorithmic reasoning tasks. Two sequence learning problems, **Palindrome Recognition** and **Modular Addition**, are used to compare the strengths and limitations of both models in terms of learning dynamics, accuracy, and generalization.

Built using **PyTorch** and **PyTorch Lightning**, the project provides a modular framework for training, evaluating, and comparing different neural architectures on synthetic algorithmic datasets.

---

## Overview

While Transformers have become the dominant architecture in modern deep learning, recurrent models remain competitive for certain sequential reasoning tasks. This project explores how both architectures perform on problems that require learning underlying algorithms rather than memorizing patterns.

The implemented framework includes:

- Recurrent Neural Network (RNN) models
- Transformer models
- Synthetic dataset generation
- Training with PyTorch Lightning
- Evaluation and comparison on multiple algorithmic tasks

---

## Tasks

### Palindrome Recognition

Given an input sequence, the model predicts whether the sequence is a palindrome.

Example:

```
Input:  [1, 0, 1, 0, 1]
Output: True
```

---

### Modular Addition

The model learns modular arithmetic by predicting

```
(a + b) mod N
```

Example:

```
Input:
7 + 12 (mod 13)

Output:
6
```

This task evaluates the model's ability to learn arithmetic operations rather than memorizing examples.

---

## Implemented Models

### Recurrent Neural Network (RNN)

- Embedding layer
- Recurrent sequence encoder
- Fully connected classifier

### Transformer

- Token embeddings
- Positional embeddings
- Multi-Head Self-Attention
- Feed-Forward Network
- Classification head

---

## Project Structure

```
project3/
│
├── src/
│   ├── configs/
│   │   ├── modular_addition/
│   │   └── palindrome/
│   │
│   ├── data/
│   │   ├── modular_addition.py
│   │   └── palindrome.py
│   │
│   ├── lightning_modules/
│   │   ├── modular_addition/
│   │   └── palindrome/
│   │
│   ├── models/
│   │   ├── recurrent.py
│   │   └── transformer.py
│   │
│   └── train.py
│
├── requirements.txt
└── Deep Learning - Project 3 Documentation.pdf
```

---

## Features

- PyTorch Lightning training pipeline
- Configurable experiments
- Modular architecture
- Synthetic dataset generation
- Transformer implementation
- Recurrent Neural Network implementation
- Training and validation logging
- Easy experimentation through configuration files

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/project3.git
cd project3
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Train an RNN model

```bash
python src/train.py --config recurrent
```

Train a Transformer model

```bash
python src/train.py --config transformer
```

Configuration files allow changing:

- Model architecture
- Learning rate
- Batch size
- Dataset parameters
- Training epochs

---

## Technologies

- Python
- PyTorch
- PyTorch Lightning
- NumPy

---

## Educational Objectives

This project explores the differences between recurrent and attention-based architectures on algorithmic sequence learning tasks. It provides practical experience with:

- Sequence modeling
- Recurrent Neural Networks
- Transformer architectures
- Self-attention
- Algorithmic generalization
- Deep learning experimentation using PyTorch Lightning

---

## Results

The project compares RNNs and Transformers on:

- Training convergence
- Validation accuracy
- Learning efficiency
- Generalization to unseen sequences

The experiments provide insight into how different neural architectures learn structured algorithmic problems and highlight the strengths of attention-based models compared to recurrent approaches.

---

## Future Improvements

- GRU and LSTM baselines
- Larger Transformer variants
- Additional algorithmic reasoning tasks
- Attention visualization
- Hyperparameter search
- Benchmark on longer sequences

---

## License

This project was developed for educational purposes as part of a university Deep Learning course.
