"""Train-only scaler and correctly shaped one-step LSTM."""
import os
import random
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def training_sequences(closes, lookback=14):
    values=np.asarray(closes,dtype=float).reshape(-1,1)
    if lookback<2 or len(values)<=lookback or not np.isfinite(values).all():
        raise ValueError("Insufficient or invalid price history for LSTM")
    scaler=MinMaxScaler().fit(values)
    scaled=scaler.transform(values)
    x=np.stack([scaled[i-lookback:i] for i in range(lookback,len(scaled))])
    y=scaled[lookback:]
    return x, y, scaler

class LSTMForecaster:
    name="lstm"
    version="lstm-v1"
    def __init__(self, lookback=14, epochs=3, units=16, seed=42):
        self.lookback=lookback
        self.epochs=epochs
        self.units=units
        self.seed=seed
        self.version=f'lstm-v1-lb{lookback}-epochs{epochs}-units{units}-seed{seed}'

    def forecast(self, history, features=None):
        # Caller passes only data known at origin. No fitting on holdout.
        os.environ.setdefault("TF_DETERMINISTIC_OPS","1")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0")
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS","1")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
        import tensorflow as tf
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.seed)
        tf.config.experimental.enable_op_determinism()
        random.seed(self.seed)
        x,y,scaler=training_sequences(history.Close.to_numpy(),self.lookback)
        model=tf.keras.Sequential([tf.keras.Input((self.lookback,1)),
                                   tf.keras.layers.LSTM(self.units),
                                   tf.keras.layers.Dense(1)])
        model.compile(optimizer="adam", loss="mse")
        # Train on explicit chronological batches to avoid tf.data shuffle/thread pools.
        for _ in range(self.epochs):
            for start in range(0,len(x),32):
                model.train_on_batch(x[start:start+32],y[start:start+32])
        window=scaler.transform(history.Close.to_numpy()[-self.lookback:].reshape(-1,1))
        prediction=model(window.reshape(1,self.lookback,1),training=False).numpy()
        result=float(scaler.inverse_transform(prediction)[0,0])
        if not np.isfinite(result) or result<=0:
            raise ValueError("LSTM returned invalid price; no forecast emitted")
        return result
