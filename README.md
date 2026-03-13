# Continual Learning Approach for Multi-Crop Disease Identification

A deep learning framework that implements **continual learning** for plant disease classification across multiple crop types. This approach addresses the challenge of **catastrophic forgetting** when learning new disease classes sequentially, using **experience replay** and **class-incremental learning** strategies.

## Overview

Traditional deep learning models suffer from catastrophic forgetting when trained on new tasks sequentially. This project demonstrates how continual learning techniques can enable a single model to:
- Learn new crop diseases without forgetting previously learned ones
- Incrementally expand its classification capabilities
- Maintain high accuracy across all learned disease classes

## Methodology

### Model Architecture
- **Base Model**: Xception (pretrained on ImageNet)
- **Input Size**: 299×299 RGB images
- **Classifier**: Dynamically expandable fully connected layer

### Continual Learning Strategy
1. **Class-Incremental Learning**: New disease classes are added by expanding the classifier head while preserving weights for existing classes
2. **Experience Replay**: A buffer of samples from previously learned tasks is maintained and replayed during training on new tasks
3. **Knowledge Preservation**: Old classifier weights are copied to the expanded network to retain learned representations

### Training Pipeline
```
Dataset 1 (Potato) → Train → Expand Classifier → Dataset 2 (Cherry) → Train with Replay → ... → Dataset N
```

## Datasets

The model is trained incrementally on the following crop disease datasets:

| Dataset | Classes | Diseases |
|---------|---------|----------|
| Potato | 3 | Early Blight, Late Blight, Healthy |
| Cherry | 2 | Powdery Mildew, Healthy |
| Tomato | 4 | Bacterial Spot, Early Blight, Late Blight, Healthy |

**Total Classes**: 9 disease/health categories across 3 crop types

## Results

### Performance Comparison: With vs Without Experience Replay

| Approach | Potato (After Cherry) | Combined Accuracy |
|----------|----------------------|-------------------|
| Without Replay | 56.84% (-42.93%) | 77.07% |
| With Replay | 86.77% (-13.00%) | 96.21% |

### Final Model Performance (With Replay)

| Dataset | Accuracy | Precision | Recall | F1-Score | Kappa |
|---------|----------|-----------|--------|----------|-------|
| Potato | 99.77% | 99.78% | 99.77% | 99.77% | 0.996 |
| Cherry | 100.00% | 100.00% | 100.00% | 100.00% | 1.000 |
| Tomato | 98.79% | 98.79% | 98.79% | 98.79% | 0.984 |
| **Combined** | **96.21%** | **96.43%** | **96.21%** | **96.23%** | **0.947** |

### Key Findings
- **Catastrophic Forgetting**: Without replay, accuracy on previous tasks drops by ~40%
- **Replay Buffer Effectiveness**: Using 200 samples per previous task significantly reduces forgetting
- **Final Performance**: The continual learning model achieves >96% combined accuracy across all crops

## Project Structure

```
├── R1.ipynb    # GAN-based continual learning experiment
├── R2.ipynb    # Xception baseline (Potato → Cherry)
├── R3.ipynb    # Continual learning with replay (Potato → Cherry → Tomato)
├── R4.ipynb    # Extended training with additional dataset
├── R5.ipynb    # Alternative dataset experiment
├── R6.ipynb    # Final model with full replay strategy
├── R7.ipynb    # Extended evaluation and final results
└── README.md
```

## Requirements

```
torch>=2.0.0
torchvision>=0.15.0
timm>=1.0.0
scikit-learn>=1.0.0
numpy>=1.20.0
tqdm
```

## Usage

### Training a New Task

```python
import torch
import timm

# Load previous model checkpoint
checkpoint = torch.load("previous_model.pth")
model = timm.create_model("xception", pretrained=False)
model.reset_classifier(checkpoint["total_classes"])
model.load_state_dict(checkpoint["model_state_dict"])

# Expand classifier for new classes
old_classes = model.get_classifier().out_features
new_total_classes = old_classes + num_new_classes

new_fc = nn.Linear(in_features, new_total_classes)
new_fc.weight.data[:old_classes] = model.get_classifier().weight.data
new_fc.bias.data[:old_classes] = model.get_classifier().bias.data
model.fc = new_fc

# Create replay buffer from old datasets
replay_dataset = ConcatDataset([
    get_replay_subset(old_dataset_1, replay_size=200),
    get_replay_subset(old_dataset_2, replay_size=200),
])

# Combine new data with replay
final_train = ConcatDataset([new_dataset, replay_dataset])

# Train
train_model(model, final_train, epochs=3)
```

### Evaluation

```python
def evaluate(model, dataset):
    model.eval()
    # Returns: Accuracy, Precision, Recall, F1, Kappa, AUC
    ...
```

## Continual Learning Techniques Explored

1. **Naive Fine-tuning**: Direct training on new tasks (baseline, shows catastrophic forgetting)
2. **Experience Replay**: Storing and replaying samples from previous tasks
3. **Class-Incremental Expansion**: Dynamically growing the classification head
4. **GAN-based Replay** (R1): Using generative models to synthesize old task data

## Future Work

- [ ] Implement Elastic Weight Consolidation (EWC)
- [ ] Add Learning without Forgetting (LwF) approach
- [ ] Explore generative replay with improved GANs
- [ ] Extend to more crop types and diseases
- [ ] Deploy as a mobile/web application

## Citation

If you use this work, please cite:

```bibtex
@project{continual_crop_disease,
  title={Continual Learning Approach for Multi-Crop Disease Identification},
  author={Saud},
  year={2026}
}
```

## License

This project is for academic and research purposes.

## Acknowledgments

- PlantVillage Dataset for crop disease images
- PyTorch and timm library for model implementations
- Google Colab for GPU compute resources
