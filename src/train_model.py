import tensorflow as tf
from tensorflow.keras import layers, models
from dataset_loader import load_datasets
import json
import matplotlib.pyplot as plt
import os

def build_robust_cnn(input_shape=(64, 64, 1), num_classes=5):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # data augmentation to prevent overfitting & dominance
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1),
        
        layers.Rescaling(1./255),
        
        # Conv block 1 only sees sharp changes in contrast
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # block2 starts finding geometric primitives: sharp corners, curves,
        # and like gap in fingers.
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        # block 3 layer combines the corners and shapes from b2
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Conv Block 4 (ADDED FOR HIGHER CAPACITY STRENGTH)
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'), # Increased from 128 to 256
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def train():
    img_size = (64, 64)
    batch_size = 32
    
    with open('models/labels.json', 'r') as f:
        labels = json.load(f)
    num_classes = len(labels)
    
    train_ds, val_ds, _ = load_datasets('data', img_size, batch_size)
    
    model = build_robust_cnn(input_shape=(img_size[0], img_size[1], 1), num_classes=num_classes)
    
    #  learning rate.
    custom_optimizer = tf.keras.optimizers.Adam(learning_rate=0.002)
    
    model.compile(
        optimizer=custom_optimizer,
        loss='sparse_categorical_crossentropy', #measure error and calculate penality.
        metrics=['accuracy']
    )
    
    # model evaluate itself and saves the best weights based on validation loss.
    # early stopping is used to prevent overfitting.
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint('models/best_model.keras', save_best_only=True, monitor='val_loss'),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    ]
    
    #it's actual traning routine, perform back and forwar p.
    print("Starting training routine...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=30, 
        callbacks=callbacks
    )
    
    model.save('models/gesture_cnn.keras')
    print("Training finished successfully. Saved updated model weights.")



# =========================== graphs =============================
    print("Generating performance graphs...")
    
    # Extract the metrics from the training history
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    
    epochs_run = range(1, len(acc) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # --- Graph 1: Accuracy ---
    plt.subplot(1, 2, 1)
    plt.plot(epochs_run, acc, label='Training Accuracy', color='blue', marker='o', markersize=4)
    plt.plot(epochs_run, val_acc, label='Validation Accuracy', color='green', marker='s', markersize=4)
    plt.title('Model Accuracy over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # --- Graph 2: Loss (Error Rate) ---
    plt.subplot(1, 2, 2)
    plt.plot(epochs_run, loss, label='Training Loss', color='red', marker='o', markersize=4)
    plt.plot(epochs_run, val_loss, label='Validation Loss', color='orange', marker='s', markersize=4)
    plt.title('Model Loss (Error) over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Adjust layout so labels don't overlap, save to disk, and display
    plt.tight_layout()
    graph_path = os.path.join('models', 'training_performance.png')
    plt.savefig(graph_path)
    print(f"Graphs successfully saved to: {graph_path}")
    
    # Pops open a window showing the graphs to the user immediately
    plt.show()



if __name__ == '__main__':
    train()