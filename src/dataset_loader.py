import tensorflow as tf
import os

def load_datasets(data_dir, img_size=(64, 64), batch_size=32, val_split=0.2):
    train_dir = os.path.join(data_dir, 'train', 'train')
    test_dir = os.path.join(data_dir, 'test', 'test')
    
    # CRITICAL: Added '14' to whitelist the new close action folder
    target_classes = ['0', '1', '2', '3', '5', '14']
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=val_split,
        subset="training",
        seed=123,
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        class_names=target_classes
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=val_split,
        subset="validation",
        seed=123,
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        class_names=target_classes
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        color_mode="grayscale",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        class_names=target_classes
    )
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds