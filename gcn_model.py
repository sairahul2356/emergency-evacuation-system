import os
import numpy as np
import networkx as nx

class GCNLayer:
    def __init__(self, in_features, out_features, activation='relu'):
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        
        # He initialization
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.W = np.random.uniform(-limit, limit, (in_features, out_features))
        
        self.dW = np.zeros_like(self.W)
        self.last_A_hat_X = None
        self.last_Z = None
        
    def forward(self, A_hat, X):
        # A_hat_X shape: (N, in_features)
        self.last_A_hat_X = A_hat.dot(X)
        self.last_Z = self.last_A_hat_X.dot(self.W)
        return self._activate(self.last_Z)

    def forward_identity(self, X):
        self.last_A_hat_X = X
        self.last_Z = self.last_A_hat_X.dot(self.W)
        return self._activate(self.last_Z)

    def _activate(self, Z):
        if self.activation == 'relu':
            return np.maximum(0, Z)
        elif self.activation == 'sigmoid':
            return 1.0 / (1.0 + np.exp(-np.clip(Z, -500, 500)))
        else:
            return Z

    def backward(self, A_hat, dOut):
        dZ = self._deactivate(dOut)
        # dW = (A_hat * X)^T * dZ
        self.dW = self.last_A_hat_X.T.dot(dZ)
        # dX = A_hat * dZ * W^T
        dX = A_hat.dot(dZ).dot(self.W.T)
        return dX
        
    def backward_identity(self, dOut):
        dZ = self._deactivate(dOut)
        self.dW = self.last_A_hat_X.T.dot(dZ)
        dX = dZ.dot(self.W.T)
        return dX

    def _deactivate(self, dOut):
        if self.activation == 'relu':
            return dOut * (self.last_Z > 0)
        elif self.activation == 'sigmoid':
            s = 1.0 / (1.0 + np.exp(-np.clip(self.last_Z, -500, 500)))
            return dOut * s * (1 - s)
        else:
            return dOut
        
    def update(self, lr):
        self.W -= lr * self.dW


class RiskGCN:
    def __init__(self):
        # Layer 1: 4 -> 64 (ReLU)
        # Layer 2: 64 -> 32 (ReLU)
        # Output: 32 -> 1 (Sigmoid)
        self.layer1 = GCNLayer(4, 64, activation='relu')
        self.layer2 = GCNLayer(64, 32, activation='relu')
        self.layer3 = GCNLayer(32, 1, activation='sigmoid')
        
    def prepare_A_hat(self, G):
        """
        Computes D^(-1/2) * (A + I) * D^(-1/2) using scipy sparse matrices.
        This is extremely memory-efficient and fast, resolving any ArrayMemoryError.
        """
        try:
            import scipy.sparse as sp
            N = G.number_of_nodes()
            # Get adjacency matrix as a sparse matrix in CSR format
            adj = nx.adjacency_matrix(G, weight=None).astype(np.float32)
            # Add self-connections (Identity matrix)
            I = sp.eye(N, dtype=np.float32, format='csr')
            A_hat_unnorm = adj + I
            
            # Compute degrees (sum along rows)
            degrees = np.array(A_hat_unnorm.sum(axis=1)).flatten()
            degrees[degrees == 0] = 1.0
            
            # Compute D^(-1/2)
            inv_D_sqrt = 1.0 / np.sqrt(degrees)
            
            # Create diagonal sparse matrix
            D_inv_sqrt = sp.diags(inv_D_sqrt, dtype=np.float32)
            
            # A_hat = D_inv_sqrt * A_hat_unnorm * D_inv_sqrt
            A_hat = D_inv_sqrt.dot(A_hat_unnorm).dot(D_inv_sqrt)
            return A_hat
        except Exception as e:
            print(f"Warning: Sparse matrix computation failed ({e}). Falling back to dense.")
            N = G.number_of_nodes()
            # Use float32 to cut memory in half
            A_hat_unnorm = nx.to_numpy_array(G, weight=None, dtype=np.float32)
            # Add diagonal eye in-place to avoid creating an NxN identity matrix
            np.fill_diagonal(A_hat_unnorm, A_hat_unnorm.diagonal() + 1.0)
            
            D = np.sum(A_hat_unnorm, axis=1)
            D[D == 0] = 1.0
            
            inv_D_sqrt = 1.0 / np.sqrt(D)
            A_hat = A_hat_unnorm * inv_D_sqrt[:, np.newaxis] * inv_D_sqrt[np.newaxis, :]
            return A_hat
        
    def forward(self, A_hat, X):
        if A_hat is None:
            H1 = self.layer1.forward_identity(X)
            H2 = self.layer2.forward_identity(H1)
            Out = self.layer3.forward_identity(H2)
        else:
            H1 = self.layer1.forward(A_hat, X)
            H2 = self.layer2.forward(A_hat, H1)
            Out = self.layer3.forward(A_hat, H2)
        return Out
        
    def backward(self, A_hat, dOut):
        if A_hat is None:
            dX3 = self.layer3.backward_identity(dOut)
            dX2 = self.layer2.backward_identity(dX3)
            dX1 = self.layer1.backward_identity(dX2)
        else:
            dX3 = self.layer3.backward(A_hat, dOut)
            dX2 = self.layer2.backward(A_hat, dX3)
            dX1 = self.layer1.backward(A_hat, dX2)
        
    def update(self, lr):
        self.layer1.update(lr)
        self.layer2.update(lr)
        self.layer3.update(lr)
        
    def save_weights(self, dir_path="gcn_weights"):
        os.makedirs(dir_path, exist_ok=True)
        np.save(os.path.join(dir_path, "layer1_W.npy"), self.layer1.W)
        np.save(os.path.join(dir_path, "layer2_W.npy"), self.layer2.W)
        np.save(os.path.join(dir_path, "output_W.npy"), self.layer3.W)
        
    def load_weights(self, dir_path="gcn_weights"):
        self.layer1.W = np.load(os.path.join(dir_path, "layer1_W.npy"))
        self.layer2.W = np.load(os.path.join(dir_path, "layer2_W.npy"))
        self.layer3.W = np.load(os.path.join(dir_path, "output_W.npy"))

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / (ss_tot + 1e-8))

def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def train_gcn():
    print("Loading training data...")
    # Load and combine Benito Juarez and Mongar
    try:
        X_bj = np.load("training_data/features_BenitoJuarez.npy")
        X_mg = np.load("training_data/features_Mongar.npy")
        X_test = np.load("training_data/features_RIAU.npy")
    except FileNotFoundError:
        print("Data not found. Run feature_extractor.py first.")
        return

    data_train_val = np.vstack([X_bj, X_mg])
    np.random.seed(42)
    np.random.shuffle(data_train_val)
    
    val_split = int(0.9 * len(data_train_val))
    train_data = data_train_val[:val_split]
    val_data = data_train_val[val_split:]
    
    X_train = train_data[:, :4]
    y_train = train_data[:, 4:5]
    
    X_val = val_data[:, :4]
    y_val = val_data[:, 4:5]
    
    X_test_feats = X_test[:, :4]
    y_test = X_test[:, 4:5]
    
    model = RiskGCN()

    epochs     = 50
    batch_size = 512
    lr         = 0.005   # higher initial LR; decayed every 15 epochs

    print(f"Training for {epochs} epochs on {len(X_train)} samples...")
    print("-" * 75)

    best_val_r2  = -999.0
    best_weights = None

    for epoch in range(epochs):
        indices = np.arange(len(X_train))
        np.random.shuffle(indices)

        train_loss = 0.0
        batches    = 0

        # Halve the learning rate every 15 epochs
        current_lr = lr * (0.5 ** (epoch // 15))

        for start in range(0, len(X_train), batch_size):
            idx     = indices[start:start + batch_size]
            X_batch = X_train[idx]
            y_batch = y_train[idx]

            # Forward — pass None for A_hat (batch samples are independent)
            preds = model.forward(None, X_batch)

            # MSE loss + gradient
            loss  = np.mean((preds - y_batch) ** 2)
            dOut  = 2.0 * (preds - y_batch) / len(X_batch)

            train_loss += loss
            batches    += 1

            # Backward + update
            model.backward(None, dOut)
            model.update(current_lr)

        train_loss /= batches

        # ── Validation ────────────────────────────────────────────────────
        val_preds  = model.forward(None, X_val)
        val_loss   = mse(y_val, val_preds)
        val_mae_v  = mae(y_val, val_preds)
        val_r2     = r_squared(y_val, val_preds)

        # Save best model weights
        if val_r2 > best_val_r2:
            best_val_r2  = val_r2
            best_weights = (
                model.layer1.W.copy(),
                model.layer2.W.copy(),
                model.layer3.W.copy(),
            )

        print(f"Epoch {epoch+1:02d}/{epochs} | LR: {current_lr:.5f} | "
              f"Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f} | "
              f"Val MAE: {val_mae_v:.4f} | Val R2: {val_r2:.4f}")

    # Restore best weights before saving
    model.layer1.W, model.layer2.W, model.layer3.W = best_weights
    print("-" * 75)
    print(f"Best Validation R2: {best_val_r2:.4f}")

    # ── Cross-building generalisation test on RIAU ────────────────────────
    print("\nTesting on cross-building RIAU dataset (unseen during training)...")
    test_preds = model.forward(None, X_test_feats)
    test_loss  = mse(y_test, test_preds)
    test_mae_v = mae(y_test, test_preds)
    test_r2    = r_squared(y_test, test_preds)

    print(f"  Test MSE : {test_loss:.4f}")
    print(f"  Test MAE : {test_mae_v:.4f}")
    print(f"  Test R2  : {test_r2:.4f}")

    if test_r2 >= 0.65:
        print("  [OK] Cross-building generalisation target met (R2 >= 0.65)")
    else:
        print("  [X] R2 below 0.65 -- consider re-running feature_extractor.py with more runs")

    model.save_weights()
    print("\nSaved best trained weights to gcn_weights/")

if __name__ == "__main__":
    train_gcn()
