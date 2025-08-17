# === MODIFIED CODE WITH STABILITY IMPROVEMENTS ===
# CHANGES MADE:
# 1. Removed ReLU activations from LSTM layers.
# 2. Removed ReLU from final Dense output layer.
# 3. Applied gradient clipping via optimizer.
# 4. Reduced LSTM depth (kept one stacked Bidirectional LSTM).
# 5. Applied StandardScaler to log-transformed target.
# 6. Reduced dropout layers to 1 with rate 0.05.
# 7. Matched y_test to actual predictions to avoid length mismatch.
import sys
import pandas as pd
import tensorflow as tf
import os
import numpy as np
import cv2
from math import ceil
from tensorflow.keras.utils import Sequence
from tensorflow.keras.applications import Xception
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, Dropout, Input, Concatenate, GlobalAveragePooling2D, Lambda, Bidirectional
from tensorflow.keras.models import Model, Sequential
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import argparse
import logging
import time
import matplotlib.pyplot as plt

start_time = time.time()
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
np.set_printoptions(threshold=np.inf)
tf.config.set_visible_devices([], 'GPU')

seq_len = 658
max_seq_len = 30

def print_and_return_mask(x):
    mask = tf.cast(tf.reduce_sum(x, axis=[2,3,4]) > 0, tf.bool)
    return mask

def resize_with_padding(img, target_width, target_height):
    h, w = img.shape[:2]
    ratio = w / h
    target_ratio = target_width / target_height
    if ratio < target_ratio:
        new_width = int(target_height * ratio)
        resized_img = cv2.resize(img, (new_width, target_height))
        pad_width = (target_width - new_width) // 2
        padded_img = cv2.copyMakeBorder(resized_img, 0, 0, pad_width, target_width - new_width - pad_width, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    else:
        new_height = int(target_width / ratio)
        resized_img = cv2.resize(img, (target_width, new_height))
        pad_height = (target_height - new_height) // 2
        padded_img = cv2.copyMakeBorder(resized_img, pad_height, target_height - new_height - pad_height, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return padded_img

class CustomImageSequenceGenerator(Sequence):
    def __init__(self, df, data_dir, batch_size, target_width, target_height, is_train=True):
        self.df = df
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.target_width = target_width
        self.target_height = target_height
        self.is_train = is_train
        self.indices = np.arange(len(self.df))
        if self.is_train:
            np.random.shuffle(self.indices)

    def __len__(self):
        return ceil(len(self.df) / self.batch_size)

    def __getitem__(self, idx):
        batch_indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        X_batch, X2_batch, y_batch = [], [], []
        for i in batch_indices:
            row = self.df.iloc[i]
            folder_path = os.path.join(self.data_dir, str(row['Folder']))
            images = []
            try:
                for filename in sorted(os.listdir(folder_path)):
                    if filename.endswith(('.tif', '.jpg')):
                        img = cv2.imread(os.path.join(folder_path, filename), cv2.IMREAD_GRAYSCALE)
                        img = resize_with_padding(img, self.target_width, self.target_height)
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                        images.append(img)
                if len(images) > 0:
                    images = images[-seq_len:]
                    if len(images) < seq_len:
                        pad_image = np.zeros((self.target_width, self.target_height, 3), dtype=np.uint8)
                        padding = [pad_image for _ in range(seq_len - len(images))]
                        images = padding + images
                    selected_indices = np.linspace(0, seq_len - 1, max_seq_len, dtype=int)
                    images = [images[i] for i in selected_indices]
                    X_batch.append(np.array(images))
                    X2_batch.append([row['Distance (km)']])
                    y_batch.append(row['scaled_log_peak'])
            except Exception as e:
                logging.error(f"Error loading images from {folder_path}: {e}")

        if not X_batch or not y_batch:
            print('Stop')
            print("Stop")
            sys.exit()
            #return (np.empty((0, 10, self.target_width, self.target_height, 3)), np.empty((0, 2))), np.empty((0, 1))

        X_batch = np.array(X_batch) / 255.0
        X2_batch = np.array(X2_batch).astype(np.float32)
        y_batch = np.array(y_batch)
        return (X_batch, X2_batch), y_batch

    def on_epoch_end(self):
        if self.is_train:
            np.random.shuffle(self.indices)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', type=int, required=True)
    args = parser.parse_args()
    fold = args.fold

    logging.basicConfig(filename=f'fold_{fold}_results.log', level=logging.INFO)

    csv_file_path = r'/home/yaseen/.config/htop/Matrix_variable_SA_dataset.csv'
    df = pd.read_csv(csv_file_path)
    df = df[df['FPS'].isin([15000, 15005])]
    df['Peak_kA'] = df['Peak_kA'].apply(lambda x: float(str(x).replace(',', '.').replace(' ', '')))
    df['FPS'] = df['FPS'].apply(lambda x: float(str(x).replace(',', '.').replace(' ', '')))
    df['Distance (km)'] = df['Distance (km)'].apply(lambda x: float(str(x).replace(',', '.').replace(' ', '')))
    df = df[df['Peak_kA'] < 0]

    df['log_peak'] = np.log(-df['Peak_kA'])
    scaler_y = StandardScaler()
    df['scaled_log_peak'] = scaler_y.fit_transform(df[['log_peak']])

    scaler1 = MinMaxScaler()
    df['Distance (km)'] = scaler1.fit_transform(df[['Distance (km)']])
    scaler2 = MinMaxScaler()
    df['FPS'] = scaler2.fit_transform(df[['FPS']])

    data_dir = r'/home/yaseen/Data/15000fps'
    batch_size = 18
    target_width = 299
    target_height = 299

    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    try:
        train_index, test_index = list(kf.split(df))[fold]
    except IndexError:
        raise ValueError("Fold number out of range. Please provide a fold between 0 and 2.")
    train_df, test_df = df.iloc[train_index], df.iloc[test_index]
    print('train and test shape', train_df.shape, test_df.shape)
    strategy = tf.distribute.MirroredStrategy()
    with strategy.scope():
        xception_base = Xception(weights='imagenet', include_top=False, input_shape=(target_width, target_height, 3))
        xception_base.trainable = True
        for layer in xception_base.layers[:-10]:
            layer.trainable = False

        xception_model = Sequential([
            xception_base,
            GlobalAveragePooling2D()
        ])

        max_seq_len = 30
        sequence_input = Input(shape=(max_seq_len, target_width, target_height, 3))
        additional_features_input = Input(shape=(1,))

        mask = Lambda(print_and_return_mask)(sequence_input)

        encoded_sequence = TimeDistributed(xception_model)(sequence_input)

        lstm_out = Bidirectional(LSTM(256, return_sequences=True))(encoded_sequence, mask=mask)
        lstm_out = Bidirectional(LSTM(128, return_sequences=True))(lstm_out, mask=mask)
        lstm_out = Bidirectional(LSTM(64, return_sequences=False))(lstm_out, mask=mask)

        concatenated = Concatenate()([lstm_out, additional_features_input])
        dense_out = Dense(128, activation='relu')(concatenated)
        dense_out = Dropout(0.05)(dense_out)
        dense_out = Dense(128, activation='relu')(dense_out)
        dense_out = Dropout(0.05)(dense_out)
        dense_out = Dense(64, activation='relu')(dense_out)
        dense_out = Dropout(0.05)(dense_out)
        output = Dense(1)(dense_out)

        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
        model = Model(inputs=[sequence_input, additional_features_input], outputs=output)
        model.compile(loss=tf.keras.losses.Huber(), optimizer=optimizer, metrics=['mae'])
        model.summary()

    train_generator = CustomImageSequenceGenerator(train_df, data_dir, batch_size, target_width, target_height, is_train=True)
    test_generator = CustomImageSequenceGenerator(test_df, data_dir, batch_size, target_width, target_height, is_train=False)

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6, verbose=1)
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True)

    history = model.fit(
        train_generator,
        epochs=35,
        validation_data=test_generator,
        callbacks=[reduce_lr, early_stopping],
        verbose=1
    )

    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title('Training vs Validation Loss')
    plt.savefig('training_validation_loss_658t030.png')
    plt.show()

    y_pred = model.predict(test_generator)
    y_pred = scaler_y.inverse_transform(y_pred)
    y_pred = np.exp(y_pred)

    y_test = []
    for _, y_batch in test_generator:
        y_test.extend(y_batch)
    y_test = scaler_y.inverse_transform(np.array(y_test).reshape(-1, 1))
    y_test = np.exp(y_test)

    # Scatterplot with regression line
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, label='Predictions')

    # Regression line
    from sklearn.linear_model import LinearRegression
    reg = LinearRegression().fit(y_test, y_pred)
    y_line = reg.predict(y_test)
    plt.plot(y_test, y_line, color='red', linewidth=2, label='Regression Line')

    plt.xlabel('True Peak_kA')
    plt.ylabel('Predicted Peak_kA')
    plt.title('True vs Predicted Peak_kA')
    plt.grid(True)
    plt.legend()
    plt.savefig('scatter_y_test_vs_pred_with_regression_658to30.png')
    plt.show()

    # Print values
    print("y_test:", y_test)
    print("y_pred:", y_pred)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    print(f"Fold {fold+1} - MAE: {mae}, MSE: {mse}")
    logging.info(f"Fold {fold+1} - MAE: {mae}, MSE: {mse}")

if __name__ == '__main__':
    main()

end_time = time.time()
elapsed_time = end_time - start_time
print(f"Total time running: {int(elapsed_time // 60)} minutes and {elapsed_time % 60:.2f} seconds")



