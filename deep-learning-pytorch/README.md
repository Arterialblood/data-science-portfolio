# Deep learning in PyTorch — Foundations of Deep Learning, CentraleSupélec × ESSEC (Oct–Dec 2026)

Four labs, from hand-written backpropagation to residual networks, transfer learning and recurrent sequence models.

| Notebook | What I built | Result (test set unless stated) |
|---|---|---|
| `lab1_tensors_backprop.ipynb` | Tensors; a 2-layer network trained with manually derived gradients; linear regression with `nn.Module` and SGD | hand-coded backprop loss decreases steadily; regression learns w = 3.26, b = 2.42 for y = 3x + 4 after 150 SGD epochs |
| `lab2_dataloaders_convnet.ipynb` | Metadata table → custom `Dataset` → `DataLoader`; ConvNet (2 conv + 2 FC, dropout); train/val loop with best-checkpoint selection; confusion matrix; forward hooks to visualise feature maps | MNIST accuracy 99.0% |
| `lab3_resnet_transfer_learning.ipynb` | Residual blocks and a mini-ResNet from scratch; torchvision ResNet-18; gradient saliency maps; pretrained ImageNet features clustered with k-means and t-SNE; fine-tuning on Imagenette with data augmentation | ResNet 99.4–99.5% with 175k parameters vs ConvNet 99.2% with 1.2M; fine-tuned ResNet-18 ~95% val. accuracy vs ~67% trained from scratch |
| `lab4_rnn_lstm_sequences.ipynb` | RNN classifier for noisy periodic signals (sine, triangle, square, sawtooth) with gradient clipping; LSTM encoder–decoder forecasting the second half of a signal; character-level RNN / LSTM / BiLSTM over 18 imbalanced classes with packed sequences, class-weighted loss and balanced-accuracy model selection | waveform classification 100%; forecast MSE 0.010; balanced accuracy RNN 0.46, LSTM 0.50, BiLSTM 0.53 (chance 0.06) |

Notes
- Lab templates are from the course; the `START CODE / END CODE` blocks are the implementations.
- Labs 1, 2 and 4 were executed on CPU. Lab 3 keeps the outputs of its original GPU run on Colab (the Imagenette data, 99 MB, is not included).
- Lab 4 downloads the names dataset of the PyTorch tutorials (`data.zip`) on first run. MNIST is downloaded by torchvision.
