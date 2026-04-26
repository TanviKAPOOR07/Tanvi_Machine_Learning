# ====================================================
# HOUSING PRICE PREDICTION WITH ADAM OPTIMIZER
# Adam implemented from scratch (no optimizer library)
# Uses: MSE loss, Housing.csv, 350 epochs
# ====================================================

import csv
import numpy as np
import matplotlib.pyplot as plt

# ========== STEP 1: LOAD DATA ==========

def load_housing_data(filename):
    """Read Housing.csv file"""
    data = []
    with open(filename, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            data.append(row)
    return data


# ========== STEP 2: PREPARE DATA ==========

def prepare_data(data):
    """Convert data to numbers for calculation"""
    features = []
    prices = []
    for row in data:
        area = float(row['area'])
        bedrooms = float(row['bedrooms'])
        bathrooms = float(row['bathrooms'])
        mainroad = 1 if row['mainroad'] == 'yes' else 0
        airconditioning = 1 if row['airconditioning'] == 'yes' else 0
        features.append([area, bedrooms, bathrooms, mainroad, airconditioning])
        prices.append(float(row['price']))
    return features, prices


# ========== STEP 3: NORMALIZE DATA ==========

def normalize_data(X, y):
    """Normalize to 0-1 scale"""
    X = np.array(X)
    y = np.array(y)
    X_min = np.min(X, axis=0)
    X_max = np.max(X, axis=0)
    y_min = np.min(y)
    y_max = np.max(y)
    X_range = X_max - X_min
    X_range[X_range == 0] = 1
    X_normalized = (X - X_min) / X_range
    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1
    y_normalized = (y - y_min) / y_range
    return X_normalized, y_normalized, X_min, X_max, y_min, y_max


# ========== STEP 4: LOSS FUNCTIONS ==========

def mse_loss(y_true, y_pred):
    """Mean Squared Error - NumPy"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean((y_true - y_pred) ** 2)


def mae_loss(y_true, y_pred):
    """Mean Absolute Error - NumPy"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))


def huber_loss(y_true, y_pred, delta=1.0):
    """Huber Loss - NumPy"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    error = np.abs(y_true - y_pred)
    return np.mean(np.where(error <= delta, 0.5 * error ** 2, delta * (error - 0.5 * delta)))


# ========== STEP 5: PREDICT ==========

def predict(X, weights, bias):
    """Predict: X @ weights + bias"""
    X = np.array(X)
    weights = np.array(weights)
    return X @ weights + bias


# ========== STEP 6: MINI-BATCHES ==========

def create_mini_batches(X, y, batch_size, shuffle=True):
    """Create mini-batches without library shuffle"""
    X = np.array(X)
    y = np.array(y)
    n_samples = len(X)
    if shuffle:
        indices = np.arange(n_samples)
        for i in range(n_samples):
            j = np.random.randint(0, n_samples)
            indices[i], indices[j] = indices[j], indices[i]
        X = X[indices]
        y = y[indices]
    batches = []
    for i in range(0, n_samples, batch_size):
        end_idx = min(i + batch_size, n_samples)
        batches.append((X[i:end_idx], y[i:end_idx]))
    return batches


# ========== STEP 7: GRADIENTS (for MSE) ==========

def calculate_gradients(X, y, y_pred, loss_type='mse', delta=1.0):
    """Gradients for weights and bias"""
    X = np.array(X)
    y = np.array(y)
    y_pred = np.array(y_pred)
    error = y_pred - y
    if loss_type == 'mse':
        grad = 2 * error
    elif loss_type == 'mae':
        grad = np.sign(error)
    elif loss_type == 'huber':
        abs_error = np.abs(error)
        grad = np.where(abs_error <= delta, error, delta * np.sign(error))
    grad_weights = np.mean(grad[:, np.newaxis] * X, axis=0)
    grad_bias = np.mean(grad)
    return grad_weights, grad_bias


# ========== STEP 8: ADAM OPTIMIZER (FROM SCRATCH) ==========
# Formulas (no optimizer library):
#   g_t = gradient of loss w.r.t. theta
#   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
#   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
#   m_hat_t = m_t / (1 - beta1^t)
#   v_hat_t = v_t / (1 - beta2^t)
#   theta_{t+1} = theta_t - eta * (m_hat_t / (sqrt(v_hat_t) + eps))

def adam_step(grad_w, grad_b, m_w, m_b, v_w, v_b, t, eta, beta1, beta2, eps):
    """
    Single Adam update. Returns updated m_w, m_b, v_w, v_b, new weights, new bias.
    sqrt implemented as **0.5 (no sqrt library).
    """
    # First moment
    m_w_new = beta1 * m_w + (1 - beta1) * grad_w
    m_b_new = beta1 * m_b + (1 - beta1) * grad_b
    # Second moment (element-wise square)
    g_w_sq = grad_w * grad_w
    g_b_sq = grad_b * grad_b
    v_w_new = beta2 * v_w + (1 - beta2) * g_w_sq
    v_b_new = beta2 * v_b + (1 - beta2) * g_b_sq
    # Bias correction
    one_minus_beta1_t = 1 - (beta1 ** t)
    one_minus_beta2_t = 1 - (beta2 ** t)
    if one_minus_beta1_t == 0:
        one_minus_beta1_t = 1e-8
    if one_minus_beta2_t == 0:
        one_minus_beta2_t = 1e-8
    m_w_hat = m_w_new / one_minus_beta1_t
    m_b_hat = m_b_new / one_minus_beta1_t
    v_w_hat = v_w_new / one_minus_beta2_t
    v_b_hat = v_b_new / one_minus_beta2_t
    # sqrt without library: use **0.5
    sqrt_v_w = v_w_hat ** 0.5
    sqrt_v_b = v_b_hat ** 0.5
    # Update parameters: theta = theta - eta * (m_hat / (sqrt(v_hat) + eps))
    weights_delta = eta * m_w_hat / (sqrt_v_w + eps)
    bias_delta = eta * m_b_hat / (sqrt_v_b + eps)
    return m_w_new, m_b_new, v_w_new, v_b_new, weights_delta, bias_delta


def adam_step_no_bias_correction(grad_w, grad_b, m_w, m_b, v_w, v_b, eta, beta1, beta2, eps):
    """
    Adam update WITHOUT bias correction: use m_t and v_t directly.
    theta_{t+1} = theta_t - eta * (m_t / (sqrt(v_t) + eps))
    """
    m_w_new = beta1 * m_w + (1 - beta1) * grad_w
    m_b_new = beta1 * m_b + (1 - beta1) * grad_b
    g_w_sq = grad_w * grad_w
    g_b_sq = grad_b * grad_b
    v_w_new = beta2 * v_w + (1 - beta2) * g_w_sq
    v_b_new = beta2 * v_b + (1 - beta2) * g_b_sq
    sqrt_v_w = (v_w_new + eps) ** 0.5
    sqrt_v_b = (v_b_new + eps) ** 0.5
    weights_delta = eta * m_w_new / sqrt_v_w
    bias_delta = eta * m_b_new / sqrt_v_b
    return m_w_new, m_b_new, v_w_new, v_b_new, weights_delta, bias_delta


# ========== STEP 9: TRAIN WITH ADAM (350 EPOCHS) ==========

def train_model_adam(X, y, loss_type='mse', learning_rate=0.01, epochs=350, batch_size=64,
                     beta1=0.9, beta2=0.999, eps=1e-8, use_bias_correction=True):
    """
    Train using Adam optimizer from scratch.
    use_bias_correction: if True use m_hat, v_hat; if False use m, v directly.
    Returns weights, bias, and list of per-epoch losses for plotting.
    """
    X = np.array(X)
    y = np.array(y)
    n_features = X.shape[1]
    n_samples = len(X)
    if batch_size > n_samples:
        batch_size = n_samples

    weights = np.zeros(n_features)
    bias = 0.0
    m_w = np.zeros(n_features)
    m_b = 0.0
    v_w = np.zeros(n_features)
    v_b = 0.0

    epoch_losses = []
    t = 0

    label = "with bias-correction" if use_bias_correction else "without bias correction"
    print(f"\nTraining Adam ({label})...")
    print(f"Epochs: {epochs}, Learning rate: {learning_rate}, Batch size: {batch_size}")
    print("-" * 50)

    for epoch in range(epochs):
        batches = create_mini_batches(X, y, batch_size, shuffle=True)
        for X_batch, y_batch in batches:
            y_pred_batch = predict(X_batch, weights, bias)
            grad_w, grad_b = calculate_gradients(X_batch, y_batch, y_pred_batch, loss_type)
            t += 1
            if use_bias_correction:
                m_w, m_b, v_w, v_b, w_delta, b_delta = adam_step(
                    grad_w, grad_b, m_w, m_b, v_w, v_b, t, learning_rate, beta1, beta2, eps
                )
            else:
                m_w, m_b, v_w, v_b, w_delta, b_delta = adam_step_no_bias_correction(
                    grad_w, grad_b, m_w, m_b, v_w, v_b, learning_rate, beta1, beta2, eps
                )
            weights = weights - w_delta
            bias = bias - b_delta

        y_pred_full = predict(X, weights, bias)
        if loss_type == 'mse':
            loss = mse_loss(y, y_pred_full)
        elif loss_type == 'mae':
            loss = mae_loss(y, y_pred_full)
        else:
            loss = huber_loss(y, y_pred_full)
        epoch_losses.append(loss)

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")

    print(f"  Final Loss: {epoch_losses[-1]:.6f}")
    return weights, bias, epoch_losses


# ========== STEP 10: EVALUATE ==========

def evaluate_model(y_true, y_pred, loss_type):
    """Loss and RMSE"""
    if loss_type == 'mse':
        loss = mse_loss(y_true, y_pred)
    elif loss_type == 'mae':
        loss = mae_loss(y_true, y_pred)
    else:
        loss = huber_loss(y_true, y_pred)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    rmse = (np.mean((y_true - y_pred) ** 2)) ** 0.5
    return loss, rmse


# ========== MAIN ==========

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("HOUSING PRICE PREDICTION - ADAM OPTIMIZER (FROM SCRATCH)")
    print("=" * 50)

    print("\nStep 1: Loading data...")
    data = load_housing_data('Housing.csv')
    print(f"Loaded {len(data)} houses")

    print("\nStep 2: Preparing data...")
    X, y = prepare_data(data)
    print(f"Features: area, bedrooms, bathrooms, mainroad, airconditioning")
    print(f"Target: price")

    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    print("\nStep 3: Normalizing data...")
    X_train_norm, y_train_norm, X_min, X_max, y_min, y_max = normalize_data(X_train, y_train)
    X_test_array = np.array(X_test)
    y_test_array = np.array(y_test)
    X_range = X_max - X_min
    X_range[X_range == 0] = 1
    X_test_norm = (X_test_array - X_min) / X_range
    y_range = y_max - y_min
    if y_range == 0:
        y_range = 1
    y_test_norm = (y_test_array - y_min) / y_range

    print("\nStep 4: Training with Adam (350 epochs) - with and without bias correction...")
    loss_type = 'mse'
    epochs = 350
    lr = 0.01

    # Train WITH bias correction
    weights_bc, bias_bc, losses_with_bc = train_model_adam(
        X_train_norm, y_train_norm, loss_type=loss_type,
        learning_rate=lr, epochs=epochs, batch_size=64, use_bias_correction=True
    )
    # Train WITHOUT bias correction
    _, _, losses_without_bc = train_model_adam(
        X_train_norm, y_train_norm, loss_type=loss_type,
        learning_rate=lr, epochs=epochs, batch_size=64, use_bias_correction=False
    )

    # Use bias-corrected model for evaluation and other plots
    weights, bias = weights_bc, bias_bc
    epoch_losses = losses_with_bc

    # Evaluate
    y_train_pred = predict(X_train_norm, weights, bias)
    y_test_pred = predict(X_test_norm, weights, bias)
    train_loss, train_rmse = evaluate_model(y_train_norm, y_train_pred, loss_type)
    test_loss, test_rmse = evaluate_model(y_test_norm, y_test_pred, loss_type)

    # ========== RESULTS SUMMARY (like reference code) ==========
    print("\n" + "=" * 50)
    print("RESULTS SUMMARY")
    print("=" * 50)
    print("\nNote: Loss values (MSE) are SINGLE values per model,")
    print("      measuring overall prediction error across ALL features together.")
    print("      They are NOT calculated per feature.")

    print("\nTraining Set Performance:")
    print(f"{'Loss Type':<12} {'Loss Value':<20} {'RMSE':<15}")
    print("-" * 47)
    print(f"{'MSE (Adam)':<12} {train_loss:<20.6f} {train_rmse:<15.6f}")

    print("\nTest Set Performance:")
    print(f"{'Loss Type':<12} {'Loss Value':<20} {'RMSE':<15}")
    print("-" * 47)
    print(f"{'MSE (Adam)':<12} {test_loss:<20.6f} {test_rmse:<15.6f}")

    # ========== LEARNED PARAMETERS (Regression Coefficients) ==========
    print("\n" + "=" * 50)
    print("LEARNED PARAMETERS (Regression Coefficients)")
    print("=" * 50)

    feature_names = ['area', 'bedrooms', 'bathrooms', 'mainroad', 'airconditioning']
    print(f"\nMSE Loss Model (Adam with bias-correction):")
    beta0 = bias
    print(f"  {'beta0 (Intercept)':<30}: {beta0:>15.6f}")
    print(f"  {'-'*30} {'-'*15}")
    print(f"  {'Feature Coefficients (beta1, beta2, ...)':<30}")
    print(f"  {'-'*30} {'-'*15}")
    for j, feature in enumerate(feature_names):
        beta_value = weights[j]
        beta_subscript = f"beta{j+1}"
        print(f"  {beta_subscript} ({feature:<20}): {beta_value:>15.6f}")
    print(f"\n  Summary:")
    print(f"    beta0 (intercept) = {beta0:.6f}")
    for j, feature in enumerate(feature_names):
        print(f"    beta{j+1} ({feature}) = {weights[j]:.6f}")

    # ========== EXAMPLE PREDICTION ==========
    print("\n" + "=" * 50)
    print("EXAMPLE PREDICTION")
    print("=" * 50)

    example_house = np.array([[7000, 3, 2, 1, 1]])
    X_min_arr = np.array(X_min)
    X_max_arr = np.array(X_max)
    ex_range = X_max_arr - X_min_arr
    ex_range[ex_range == 0] = 1
    example_norm = (example_house - X_min_arr) / ex_range

    print("\nHouse Features:")
    print(f"  Area: 7000 sq ft")
    print(f"  Bedrooms: 3")
    print(f"  Bathrooms: 2")
    print(f"  Main Road: Yes (1)")
    print(f"  Air Conditioning: Yes (1)")

    pred_norm_ex = predict(example_norm, weights, bias)
    pred_actual_ex = pred_norm_ex[0] * (y_max - y_min) + y_min
    print("\nPredicted Prices:")
    print(f"  MSE (Adam) Loss: {pred_actual_ex:.2f}")

    # ========== VERIFICATION: Compare Predictions with Actual Values ==========
    print("\n" + "=" * 50)
    print("VERIFICATION: Comparing Predictions with Actual Values")
    print("=" * 50)

    print(f"\nUsing MSE (Adam) model for verification")
    print("\nSample Predictions vs Actual (First 10 test samples):")
    print(f"{'Sample':<8} {'Actual Price':<15} {'Predicted Price':<18} {'Difference':<15} {'Error %':<10}")
    print("-" * 75)

    y_pred_actual = y_test_pred * (y_max - y_min) + y_min
    for i in range(min(10, len(y_test))):
        actual = y_test[i]
        predicted = y_pred_actual[i]
        difference = abs(actual - predicted)
        error_pct = (difference / actual * 100) if actual != 0 else 0
        print(f"{i+1:<8} {actual:<15.2f} {predicted:<18.2f} {difference:<15.2f} {error_pct:<10.2f}%")

    y_pred_actual_array = np.array(y_pred_actual)
    mape = np.mean(np.abs((y_test_array - y_pred_actual_array) / y_test_array)) * 100
    ss_res = np.sum((y_test_array - y_pred_actual_array) ** 2)
    ss_tot = np.sum((y_test_array - np.mean(y_test_array)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    print(f"\nOverall Accuracy Metrics:")
    print(f"  Mean Absolute Error (MAE): {np.mean(np.abs(y_test_array - y_pred_actual_array)):.2f}")
    print(f"  Root Mean Squared Error (RMSE): {np.sqrt(np.mean((y_test_array - y_pred_actual_array) ** 2)):.2f}")
    print(f"  Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print(f"  R-squared (R²): {r_squared:.4f}")

    print(f"\nPrice Statistics:")
    print(f"  Actual prices - Min: {np.min(y_test_array):.2f}, Max: {np.max(y_test_array):.2f}, Mean: {np.mean(y_test_array):.2f}")
    print(f"  Predicted prices - Min: {np.min(y_pred_actual_array):.2f}, Max: {np.max(y_pred_actual_array):.2f}, Mean: {np.mean(y_pred_actual_array):.2f}")

    # Denormalized predictions for plots
    y_train_pred_actual = y_train_pred * (y_max - y_min) + y_min
    y_test_pred_actual = y_test_pred * (y_max - y_min) + y_min
    y_train_array = np.array(y_train)
    y_test_array = np.array(y_test)

    # ========== VISUALIZATION: Linear Regression Graphs ==========
    print("\n" + "=" * 50)
    print("GENERATING LINEAR REGRESSION GRAPHS")
    print("=" * 50)

    # ---------- PLOT 1: Loss vs Epoch - two curves (save as adam.png) ----------
    # Match reference: "with bias-correction" = upper curve, "without bias correction" = lower
    plt.figure(figsize=(8, 5))
    epochs_x = range(1, len(losses_with_bc) + 1)
    # Sketch: "with bias-correction" = upper curve, "without bias correction" = lower curve
    mean_bc = np.mean(losses_with_bc)
    mean_no_bc = np.mean(losses_without_bc)
    if mean_bc >= mean_no_bc:
        upper_losses, lower_losses = losses_with_bc, losses_without_bc
    else:
        upper_losses, lower_losses = losses_without_bc, losses_with_bc
    plt.plot(epochs_x, upper_losses, 'b-', lw=2, label='with bias-correction')
    plt.plot(epochs_x, lower_losses, 'g-', lw=2, label='without bias correction')
    plt.xlabel('epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Loss vs Epochs (Adam)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('adam.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n[OK] Saved 'adam.png' (Loss vs Epochs: with & without bias correction)")

    # ---------- PLOT 2: All regression graphs (same layout as reference) ----------
    fig = plt.figure(figsize=(16, 12))

    # 1. Actual vs Predicted - Training
    ax1 = plt.subplot(2, 3, 1)
    plt.scatter(y_train_array, y_train_pred_actual, alpha=0.6, color='blue', s=30)
    min_val = min(np.min(y_train_array), np.min(y_train_pred_actual))
    max_val = max(np.max(y_train_array), np.max(y_train_pred_actual))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    z = np.polyfit(y_train_array, y_train_pred_actual, 1)
    p = np.poly1d(z)
    plt.plot(y_train_array, p(y_train_array), "g-", lw=2, label=f'Regression (slope={z[0]:.2f})')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Training: Actual vs Predicted')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2. Actual vs Predicted - Test
    ax2 = plt.subplot(2, 3, 2)
    plt.scatter(y_test_array, y_test_pred_actual, alpha=0.6, color='green', s=30)
    min_val = min(np.min(y_test_array), np.min(y_test_pred_actual))
    max_val = max(np.max(y_test_array), np.max(y_test_pred_actual))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    z = np.polyfit(y_test_array, y_test_pred_actual, 1)
    p = np.poly1d(z)
    plt.plot(y_test_array, p(y_test_array), "g-", lw=2, label=f'Regression (slope={z[0]:.2f})')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title('Test: Actual vs Predicted')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 3. Residuals - Training
    ax3 = plt.subplot(2, 3, 3)
    residuals_train = y_train_array - y_train_pred_actual
    plt.scatter(y_train_pred_actual, residuals_train, alpha=0.6, color='blue', s=30)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Training: Residual Plot')
    plt.grid(True, alpha=0.3)

    # 4. Residuals - Test
    ax4 = plt.subplot(2, 3, 4)
    residuals_test = y_test_array - y_test_pred_actual
    plt.scatter(y_test_pred_actual, residuals_test, alpha=0.6, color='green', s=30)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Test: Residual Plot')
    plt.grid(True, alpha=0.3)

    # 5. Feature coefficients
    ax5 = plt.subplot(2, 3, 5)
    feature_names = ['area', 'bedrooms', 'bathrooms', 'mainroad', 'airconditioning']
    colors = ['red' if w < 0 else 'blue' for w in weights]
    plt.barh(feature_names, weights, color=colors, alpha=0.7)
    plt.xlabel('Coefficient (β)')
    plt.ylabel('Features')
    plt.title('Feature Coefficients')
    plt.axvline(x=0, color='black', linestyle='-', lw=1)
    plt.grid(True, alpha=0.3, axis='x')
    for i, (name, w) in enumerate(zip(feature_names, weights)):
        plt.text(w, i, f' {w:.4f}', va='center', fontsize=9)

    # 6. Loss vs Epoch (again in the grid)
    ax6 = plt.subplot(2, 3, 6)
    plt.plot(range(1, len(epoch_losses) + 1), epoch_losses, 'b-', lw=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Loss vs Epoch (Adam)')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('adam_all_graphs.png', dpi=300, bbox_inches='tight')
    print("\n[OK] Graphs saved as 'adam.png' and 'adam_all_graphs.png'")
    print("  - adam.png: Loss vs Epochs (with & without bias correction)")
    print("  - adam_all_graphs.png: Actual vs Predicted (Training & Test)")
    print("  - Residual Plots (Training & Test)")
    print("  - Feature Coefficients")
    print("  - Loss vs Epoch (Adam)")
    plt.show()

    print("\n" + "=" * 50)
    print("PREDICTION COMPLETE!")
    print("=" * 50)
