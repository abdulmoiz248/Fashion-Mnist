# Fashion-MNIST (PyTorch Notebook Project)

Simple end-to-end Fashion-MNIST image classification practice project using PyTorch in a Jupyter notebook.

This project loads Fashion-MNIST data from a CSV file, preprocesses it, trains a fully connected neural network, and evaluates test accuracy.

## Project Structure

```text
Fashion-Mnist/
|-- fmnist_v1.ipynb
`-- README.md
```

## Features

- Data loading from CSV (label + pixel columns)
- Train/test split with `scikit-learn`
- Custom PyTorch `Dataset` + `DataLoader`
- Feed-forward neural network (`784 -> 128 -> 64 -> 10`)
- GPU support if CUDA is available
- Basic model evaluation (classification accuracy)

## Requirements

- Python 3.9+
- Jupyter Notebook or VS Code Notebook support
- Packages:
	- `torch`
	- `pandas`
	- `scikit-learn`
	- `matplotlib`

Install dependencies:

```bash
pip install torch pandas scikit-learn matplotlib notebook
```

## Dataset Format

Notebook expects a CSV where:

- Column 0 = class label (0-9)
- Columns 1-784 = flattened grayscale pixel values (0-255)

Each row corresponds to one `28x28` Fashion-MNIST image.

### Class Mapping

| Label | Class |
|------:|-------|
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

## How To Run

1. Place your dataset CSV in this project folder.
2. Open `fmnist_v1.ipynb`.
3. Update the dataset path cell if needed.
4. Run all cells in order.

## Important Path Note

Current notebook uses:

```python
df = pd.read_csv("/content/data.csv")
```

That path is typical for Google Colab. For local Windows use, change it to something like:

```python
df = pd.read_csv("data.csv")
```

or an absolute local path.

## Model Details

- Input: 784 features (flattened 28x28 image)
- Hidden layers: 128, 64 with `ReLU`
- Output: 10 logits (one per class)
- Loss: `CrossEntropyLoss`
- Optimizer: `Adam`
- Epochs: `100`
- Batch size: `64`

## Improvements You Can Try

- Add validation set and early stopping
- Track/plot train and validation loss curves
- Save best model checkpoints
- Add confusion matrix and per-class accuracy
- Try a CNN for higher accuracy

## License

For learning/practice use.
