"""
Simple Text Classification Training with DistilBERT

This script trains a small DistilBERT model on your custom dataset.
You can easily modify it to work with different types of text classification tasks.
"""

import torch
import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

class ModelTrainer:
    def __init__(self, model_name="distilbert-base-uncased", max_length=128):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.dataset = None

    def load_data(self, data_path=None, data_format="csv"):
        """
        Load your custom dataset

        Expected format:
        - CSV: columns 'text' and 'label'
        - JSON: list of {"text": "...", "label": 0/1/2...}

        If no data_path provided, creates a sample dataset
        """
        if data_path is None:
            print("No data path provided. Creating sample dataset...")
            return self._create_sample_dataset()

        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        if data_format == "csv":
            df = pd.read_csv(data_path)
            if 'text' not in df.columns or 'label' not in df.columns:
                raise ValueError("CSV must have 'text' and 'label' columns")
        elif data_format == "json":
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            df = pd.DataFrame(data)
        else:
            raise ValueError("Supported formats: 'csv', 'json'")

        return df

    def _create_sample_dataset(self):
        """Create a sample sentiment analysis dataset"""
        sample_data = [
            {"text": "I love this product! It's amazing.", "label": 1},
            {"text": "This is the worst thing I've ever bought.", "label": 0},
            {"text": "The product is okay, nothing special.", "label": 2},
            {"text": "Absolutely fantastic! Highly recommended.", "label": 1},
            {"text": "Complete waste of money. Very disappointed.", "label": 0},
            {"text": "It's decent but could be better.", "label": 2},
            {"text": "Love it! Perfect for my needs.", "label": 1},
            {"text": "Poor quality and bad customer service.", "label": 0},
            {"text": "Average product, works as expected.", "label": 2},
            {"text": "Outstanding quality and fast delivery!", "label": 1},
            {"text": "Terrible experience. Would not buy again.", "label": 0},
            {"text": "Good value for money.", "label": 2},
            {"text": "Exceeded my expectations completely!", "label": 1},
            {"text": "Not worth the price. Very disappointed.", "label": 0},
            {"text": "Decent product but shipping was slow.", "label": 2},
            {"text": "Brilliant! Exactly what I was looking for.", "label": 1},
            {"text": "Worst purchase ever. Total regret.", "label": 0},
            {"text": "It's fine, does what it's supposed to do.", "label": 2},
            {"text": "Amazing quality and great customer support!", "label": 1},
            {"text": "Broke after one day. Very poor quality.", "label": 0}
        ]

        return pd.DataFrame(sample_data)

    def prepare_dataset(self, df):
        """Prepare dataset for training"""
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Get unique labels and create label mapping
        unique_labels = sorted(df['label'].unique())
        self.label2id = {label: i for i, label in enumerate(unique_labels)}
        self.id2label = {i: label for label, i in self.label2id.items()}
        self.num_labels = len(unique_labels)

        print(f"Number of classes: {self.num_labels}")
        print(f"Label mapping: {self.label2id}")

        # Map labels to sequential IDs
        df['label'] = df['label'].map(self.label2id)

        # Split data
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
        train_df, val_df = train_test_split(train_df, test_size=0.25, random_state=42, stratify=train_df['label'])

        # Create Hugging Face datasets
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        test_dataset = Dataset.from_pandas(test_df)

        # Tokenize
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                truncation=True,
                padding=False,
                max_length=self.max_length
            )

        train_dataset = train_dataset.map(tokenize_function, batched=True)
        val_dataset = val_dataset.map(tokenize_function, batched=True)
        test_dataset = test_dataset.map(tokenize_function, batched=True)

        self.dataset = DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })

        return self.dataset

    def setup_model(self):
        """Initialize the model"""
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels,
            id2label=self.id2label,
            label2id=self.label2id
        )

    def compute_metrics(self, eval_pred):
        """Compute metrics for evaluation"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)

        precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
        accuracy = accuracy_score(labels, predictions)

        return {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }

    def train(self, output_dir="./results", num_epochs=3, batch_size=8, learning_rate=2e-5):
        """Train the model"""
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
            report_to=None,  # Disable wandb logging
            learning_rate=learning_rate,
        )

        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset['train'],
            eval_dataset=self.dataset['validation'],
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )

        print("Starting training...")
        trainer.train()

        # Evaluate on test set
        print("Evaluating on test set...")
        test_results = trainer.evaluate(self.dataset['test'])
        print(f"Test Results: {test_results}")

        # Save the model
        trainer.save_model(f"{output_dir}/final_model")
        self.tokenizer.save_pretrained(f"{output_dir}/final_model")

        return trainer

    def predict(self, texts, model_path="./results/final_model"):
        """Make predictions on new texts"""
        # Load model if not already loaded
        if self.model is None or self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)

        # Tokenize inputs
        inputs = self.tokenizer(texts, truncation=True, padding=True, return_tensors="pt", max_length=self.max_length)

        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_classes = torch.argmax(predictions, dim=-1)

        # Convert to original labels
        results = []
        for i, text in enumerate(texts):
            pred_class = predicted_classes[i].item()
            confidence = predictions[i][pred_class].item()
            original_label = self.id2label[pred_class]

            results.append({
                'text': text,
                'predicted_label': original_label,
                'confidence': confidence
            })

        return results

def main():
    """Main training function"""
    print("🚀 Starting Model Training with DistilBERT")
    print("=" * 50)

    # Initialize trainer
    trainer = ModelTrainer()

    # Load data (you can specify your own data path here)
    # For custom data: df = trainer.load_data("your_data.csv", "csv")
    df = trainer.load_data()  # Uses sample data

    print(f"Loaded {len(df)} examples")
    print(f"Label distribution:\n{df['label'].value_counts()}")

    # Prepare dataset
    dataset = trainer.prepare_dataset(df)
    print(f"Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}, Test: {len(dataset['test'])}")

    # Setup model
    trainer.setup_model()
    print(f"Model initialized: {trainer.model_name}")
    print(f"Number of parameters: {trainer.model.num_parameters():,}")

    # Train
    training_results = trainer.train(
        output_dir="./model_output",
        num_epochs=3,
        batch_size=8,
        learning_rate=2e-5
    )

    # Test predictions
    print("\n🧪 Testing predictions...")
    test_texts = [
        "This product is absolutely fantastic!",
        "I hate this, worst purchase ever.",
        "It's okay, nothing special."
    ]

    predictions = trainer.predict(test_texts)
    for pred in predictions:
        print(f"Text: {pred['text']}")
        print(f"Prediction: {pred['predicted_label']} (confidence: {pred['confidence']:.3f})")
        print("-" * 30)

    print("✅ Training completed successfully!")
    print("Model saved to: ./model_output/final_model")

if __name__ == "__main__":
    main()