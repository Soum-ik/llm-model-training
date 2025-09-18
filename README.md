# Model Training Setup

A complete training environment for fine-tuning small transformer models with your custom dataset.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Training (with sample data)
```bash
python train.py
```

### 3. Use Your Own Data
Place your data in one of these formats:

**CSV Format** (`your_data.csv`):
```csv
text,label
"I love this product!",1
"This is terrible",0
"It's okay",2
```

**JSON Format** (`your_data.json`):
```json
[
    {"text": "I love this product!", "label": 1},
    {"text": "This is terrible", "label": 0},
    {"text": "It's okay", "label": 2}
]
```

Then modify `train.py`:
```python
# Change this line:
df = trainer.load_data()

# To this:
df = trainer.load_data("your_data.csv", "csv")
```

## 📁 Project Structure

```
modelTraining/
├── requirements.txt    # Dependencies
├── train.py           # Main training script
├── README.md          # This file
├── model_output/      # Trained models (created after training)
└── logs/              # Training logs (created during training)
```

## 🔧 Model Details

- **Model**: DistilBERT (distilbert-base-uncased)
- **Size**: ~66M parameters (small and fast)
- **Task**: Text classification
- **Performance**: Retains 97% of BERT's performance while being 40% smaller

## 🛠️ Customization

### Change Model
```python
trainer = ModelTrainer(model_name="microsoft/DialoGPT-small")
```

### Adjust Training Parameters
```python
trainer.train(
    num_epochs=5,        # More epochs for better training
    batch_size=16,       # Larger batch size if you have GPU memory
    learning_rate=3e-5   # Different learning rate
)
```

### Different Max Token Length
```python
trainer = ModelTrainer(max_length=256)  # For longer texts
```

## 📊 Using Your Trained Model

After training, use your model for predictions:

```python
from train import ModelTrainer

# Load trained model
trainer = ModelTrainer()
predictions = trainer.predict([
    "This is an amazing product!",
    "I hate this so much.",
    "It's decent, nothing special."
], model_path="./model_output/final_model")

for pred in predictions:
    print(f"Text: {pred['text']}")
    print(f"Prediction: {pred['predicted_label']} (confidence: {pred['confidence']:.3f})")
```

## 🎯 Supported Tasks

- **Sentiment Analysis**: Positive/Negative/Neutral
- **Text Classification**: Any category-based classification
- **Intent Detection**: Classify user intents
- **Topic Classification**: Categorize documents by topic

## 💡 Tips for Better Results

1. **More Data**: 100+ examples per class minimum
2. **Balanced Data**: Similar number of examples for each class
3. **Quality Data**: Clean, representative examples
4. **Longer Training**: More epochs for complex tasks
5. **Validation**: Monitor validation accuracy to avoid overfitting

## 🔧 Troubleshooting

### Out of Memory
- Reduce `batch_size` to 4 or 2
- Use `max_length=64` for shorter sequences

### Poor Performance
- Increase `num_epochs` to 5-10
- Check data quality and balance
- Try different learning rates (1e-5, 5e-5)

### Slow Training
- Use GPU if available
- Reduce `max_length`
- Use smaller model like `distilbert-base-uncased`

## 📈 Next Steps

1. **Experiment** with different models and hyperparameters
2. **Collect more data** for better performance
3. **Evaluate** on held-out test data
4. **Deploy** your model using FastAPI or Streamlit
5. **Monitor** performance in production