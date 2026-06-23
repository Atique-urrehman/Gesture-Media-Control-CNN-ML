import tensorflow as tf
import numpy as np
import json
from dataset_loader import load_datasets
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate():
    img_size = (64, 64)
    batch_size = 32
    
    # load the labels map
    with open('models/labels.json', 'r') as f:
        labels_map = json.load(f)
    target_names = [labels_map[str(i)] for i in range(len(labels_map))]
    
    # load only the test dataset
    _, _, test_ds = load_datasets('data', img_size, batch_size)
    
    # 3. Load the best trained model checkpoint
    if not tf.io.gfile.exists('models/best_model.keras'):
        print("ERROR No trained model found. train the model first.")
        return
        
    model = tf.keras.models.load_model('models/best_model.keras')
    print("Model loaded successfully. Evaluating on test dataset...")
    
    # extract true labels from test dataset
    y_true = []
    for _, labels in test_ds:
        y_true.extend(labels.numpy())
    y_true = np.array(y_true)
    
    # generate predictions
    predictions = model.predict(test_ds)
    y_pred = np.argmax(predictions, axis=1)
    
    # print Text Report
    print("\n=== Classification report ====")
    print(classification_report(y_true, y_pred, target_names=target_names))
    
    # generate and Save Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Gesture Recognition Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/confusion_matrix.png')
    print("Saved confusion matrix plot to results/confusion_matrix.png")

if __name__ == '__main__':
    evaluate()