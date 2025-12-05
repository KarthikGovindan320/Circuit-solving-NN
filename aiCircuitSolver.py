import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
from sklearn.preprocessing import StandardScaler
from PIL import Image
import io

def solve_circuit(R, V_s):
    R01, R02, R12 = R
    G01, G02, G12 = 1/R01, 1/R02, 1/R12
    A = np.array([[G01 + G12, -G12], [-G12, G02 + G12]])
    b = np.array([G01 * V_s, 0.0])
    return np.linalg.solve(A, b)

def generate_dataset(n_samples=6000):
    X, Y = [], []
    for _ in range(n_samples):
        R = np.random.uniform(10, 1000, size=3) 
        V_s = np.random.uniform(1, 10)
        V = solve_circuit(R, V_s)
        X.append(np.hstack([R, V_s]))
        Y.append(V)
    return np.array(X, dtype=float), np.array(Y, dtype=float)

print("Generating dataset...")
X, Y = generate_dataset(6000)
X_train, Y_train = X[:4000], Y[:4000]
X_val, Y_val = X[4000:5000], Y[4000:5000]
X_test, Y_test = X[5000:], Y[5000:]

scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled = scaler_X.transform(X_val)
X_test_scaled = scaler_X.transform(X_test)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
Y_train_t = torch.tensor(Y_train, dtype=torch.float32)
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
Y_val_t = torch.tensor(Y_val, dtype=torch.float32)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
Y_test_t = torch.tensor(Y_test, dtype=torch.float32)


class ImprovedNet(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(4, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(0.1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        identity = x
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = x + identity
        x = self.relu(self.fc3(x))
        x = self.fc_out(x)
        return x

print("\nTraining model...")
model = ImprovedNet(hidden_dim=64)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50, factor=0.5)
loss_fn = nn.MSELoss()

train_losses, val_losses = [], []
saved_activations = None
saved_sample_idx = None
saved_epoch = None

for epoch in range(1001):
    model.train()
    optimizer.zero_grad()
    pred = model(X_train_t)
    train_loss = loss_fn(pred, Y_train_t)
    train_loss.backward()
    optimizer.step()
    train_losses.append(train_loss.item())
    
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = loss_fn(val_pred, Y_val_t)
        val_losses.append(val_loss.item())
    
    scheduler.step(val_loss)
    
    if epoch == 750 and saved_activations is None:
        random_idx = np.random.randint(0, len(X_train_t))
        saved_sample_idx = random_idx
        saved_epoch = epoch
        
        x_sample = X_train_t[random_idx:random_idx+1]
        
        activations = {}
        def hook_fn(name):
            def hook(module, input, output):
                activations[name] = output.detach()
            return hook
        
        h1 = model.fc1.register_forward_hook(hook_fn('fc1'))
        h2 = model.fc2.register_forward_hook(hook_fn('fc2'))
        h3 = model.fc3.register_forward_hook(hook_fn('fc3'))
        h_out = model.fc_out.register_forward_hook(hook_fn('fc_out'))
        
        with torch.no_grad():
            output = model(x_sample)
        
        h1.remove()
        h2.remove()
        h3.remove()
        h_out.remove()
        
        saved_activations = activations
        print(f"\n*** Captured activations at epoch {epoch}, sample {random_idx} ***")
    
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Train Loss: {train_loss.item():.6f}, Val Loss: {val_loss.item():.6f}")

print("\nTraining complete!")


plt.figure(figsize=(7, 4))

plt.plot(train_losses[50:], label='Train Loss', alpha=0.7)
plt.plot(val_losses[50:], label='Val Loss', alpha=0.7)

plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


model.eval()
with torch.no_grad():
    pred_test = model(X_test_t).numpy()

errors = np.linalg.norm(pred_test - Y_test, axis=1)
relative_errors = errors / np.linalg.norm(Y_test, axis=1) * 100

fig = plt.figure(figsize=(16, 5))

ax1 = fig.add_subplot(131)
ax1.scatter(Y_test[:,0], pred_test[:,0], alpha=0.5, s=20, label="Node 1")
ax1.scatter(Y_test[:,1], pred_test[:,1], alpha=0.5, s=20, label="Node 2")
lims = [0, max(Y_test.max(), pred_test.max())]
ax1.plot(lims, lims, 'k--', alpha=0.5, lw=2)
ax1.set_xlabel("True Voltage (V)")
ax1.set_ylabel("Predicted Voltage (V)")
ax1.set_title("Prediction vs Truth")
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')

ax2 = fig.add_subplot(132)
ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
ax2.axvline(np.mean(errors), color='r', linestyle='--', label=f'Mean: {np.mean(errors):.4f}V')
ax2.axvline(np.median(errors), color='g', linestyle='--', label=f'Median: {np.median(errors):.4f}V')
ax2.set_xlabel("Absolute Error (V)")
ax2.set_ylabel("Count")
ax2.set_title("Prediction Error Distribution")
ax2.legend()
ax2.grid(True, alpha=0.3)

ax3 = fig.add_subplot(133)
ax3.hist(relative_errors, bins=50, alpha=0.7, edgecolor='black', color='orange')
ax3.axvline(np.mean(relative_errors), color='r', linestyle='--', label=f'Mean: {np.mean(relative_errors):.2f}%')
ax3.set_xlabel("Relative Error (%)")
ax3.set_ylabel("Count")
ax3.set_title("Relative Error Distribution")
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*50)
print("TEST SET PERFORMANCE")
print("="*50)
print(f"Mean Absolute Error:  {np.mean(errors):.6f} V")
print(f"Median Absolute Error: {np.median(errors):.6f} V")
print(f"Max Error:            {np.max(errors):.6f} V")
print(f"Mean Relative Error:  {np.mean(relative_errors):.3f}%")
print(f"95th Percentile Error: {np.percentile(errors, 95):.6f} V")
print("="*50)


layer_sizes = [4, 64, 64, 64, 2]  
actual_sizes = [4, 64, 64, 64, 2]
layer_names = ['Input\n(4)', 'Hidden 1\n(64 neurons)', 'Hidden 2\n(64 neurons)', 
               'Hidden 3\n(64 neurons)', 'Output\n(2)']

def calculate_positions():
    positions = []
    max_neurons = max(layer_sizes)
    x_spacing = 3.2
    x_start = 1.5
    y_center = 5.0
    
    for layer_idx, size in enumerate(layer_sizes):
        x = x_start + layer_idx * x_spacing
        y_spacing = 9 / max(size, 1)  
        y_start = y_center - (size - 1) * y_spacing / 2
        layer_pos = [(x, y_start + i * y_spacing) for i in range(size)]
        positions.append(layer_pos)
    return positions

positions = calculate_positions()

def create_animation_frame(active_layer, active_neurons, active_connections, 
                          phase, step_desc, loss_val=None):
    fig, ax = plt.subplots(1, 1, figsize=(24, 20))
    
    ax.set_xlim(-0.5, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_aspect('equal')
    
    all_segments = []
    all_colors = []
    for layer_idx in range(len(positions) - 1):
        n_from = len(positions[layer_idx])
        n_to = len(positions[layer_idx + 1])
        sample_rate = max(1, min(n_from, n_to) // 20)  
        for i in range(0, n_from, sample_rate):
            for j in range(0, n_to, sample_rate):
                all_segments.append([positions[layer_idx][i], positions[layer_idx + 1][j]])
                all_colors.append([0.85, 0.85, 0.85, 0.1])
    
    lc_all = LineCollection(all_segments, colors=all_colors, linewidths=0.5, zorder=1)
    ax.add_collection(lc_all)
    
    active_segments = []
    active_colors = []
    for from_layer, from_idx, to_layer, to_idx in active_connections:
        if from_idx < len(positions[from_layer]) and to_idx < len(positions[to_layer]):
            active_segments.append([positions[from_layer][from_idx], 
                                   positions[to_layer][to_idx]])
            if phase == 'forward':
                active_colors.append([1, 0.3, 0.3, 0.8])
            else:
                active_colors.append([0.6, 0.3, 1, 0.8])
    
    if active_segments:
        lc_active = LineCollection(active_segments, colors=active_colors, 
                                   linewidths=2.5, zorder=3)
        ax.add_collection(lc_active)
    
    neuron_size = 0.08  
    for layer_idx, layer_pos in enumerate(positions):
        for neuron_idx, (x, y) in enumerate(layer_pos):
            is_active = (layer_idx in active_neurons and 
                        neuron_idx in active_neurons[layer_idx])
            
            if is_active:
                if phase == 'forward':
                    color = 'red'
                else:
                    color = 'purple'
                alpha = 1.0
                linewidth = 2
            else:
                color = 'lightgray'
                alpha = 0.4
                linewidth = 0.5
            
            circle = Circle((x, y), neuron_size, color=color, ec='black', 
                          alpha=alpha, linewidth=linewidth, zorder=2)
            ax.add_patch(circle)
    
    for layer_idx, name in enumerate(layer_names):
        x = 1.5 + layer_idx * 3.2
        ax.text(x, -1, name, ha='center', fontsize=12, fontweight='bold')
    
    phase_text = "FORWARD PASS" if phase == 'forward' else "BACKWARD PASS"
    title = f'{phase_text}\n{step_desc}'
    if loss_val is not None:
        title += f'\nLoss: {loss_val:.6f}'
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    if phase == 'forward':
        ax.text(0.02, 0.98, 'Red = Active neurons\nRed lines = Signal flow', 
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    else:
        ax.text(0.02, 0.98, 'Purple = Gradient flow\nPurple lines = Backpropagating', 
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    plt.close(fig)
    
    return img

frames = []

idx = saved_sample_idx
x_sample = X_train_t[idx:idx+1]
y_sample = Y_train_t[idx:idx+1]

model.eval()
with torch.no_grad():
    pred = model(x_sample)
    loss = loss_fn(pred, y_sample)
    loss_val = loss.item()

active_fc1 = [i for i in range(64) if saved_activations['fc1'][0, i].item() > 0]
active_fc2 = [i for i in range(64) if saved_activations['fc2'][0, i].item() > 0]
active_fc3 = [i for i in range(64) if saved_activations['fc3'][0, i].item() > 0]

frames.append(create_animation_frame(
    active_layer=0,
    active_neurons={0: list(range(4))},
    active_connections=[],
    phase='forward',
    step_desc='Step 1',
    loss_val=None
))


sample_connections_0_1 = [(0, i, 1, j) for i in range(4) for j in active_fc1[::max(1, len(active_fc1)//20)]]
frames.append(create_animation_frame(
    active_layer=1,
    active_neurons={0: list(range(4))},
    active_connections=sample_connections_0_1,
    phase='forward',
    step_desc='Step 2',
    loss_val=None
))

frames.append(create_animation_frame(
    active_layer=1,
    active_neurons={1: active_fc1},
    active_connections=[],
    phase='forward',
    step_desc=f'Step 3',
    loss_val=None
))

sample_connections_1_2 = [(1, i, 2, j) for i in active_fc1[::max(1, len(active_fc1)//20)] 
                          for j in active_fc2[::max(1, len(active_fc2)//20)]]
frames.append(create_animation_frame(
    active_layer=2,
    active_neurons={1: active_fc1},
    active_connections=sample_connections_1_2,
    phase='forward',
    step_desc='Step 4',
    loss_val=None
))

frames.append(create_animation_frame(
    active_layer=2,
    active_neurons={2: active_fc2},
    active_connections=[],
    phase='forward',
    step_desc=f'Step 5',
    loss_val=None
))

sample_connections_2_3 = [(2, i, 3, j) for i in active_fc2[::max(1, len(active_fc2)//20)] 
                          for j in active_fc3[::max(1, len(active_fc3)//20)]]
frames.append(create_animation_frame(
    active_layer=3,
    active_neurons={2: active_fc2},
    active_connections=sample_connections_2_3,
    phase='forward',
    step_desc='Step 6',
    loss_val=None
))

frames.append(create_animation_frame(
    active_layer=3,
    active_neurons={3: active_fc3},
    active_connections=[],
    phase='forward',
    step_desc=f'Step 7',
    loss_val=None
))

sample_connections_3_4 = [(3, i, 4, j) for i in active_fc3[::max(1, len(active_fc3)//20)] for j in range(2)]
frames.append(create_animation_frame(
    active_layer=4,
    active_neurons={3: active_fc3},
    active_connections=sample_connections_3_4,
    phase='forward',
    step_desc='Step 8',
    loss_val=None
))

frames.append(create_animation_frame(
    active_layer=4,
    active_neurons={4: list(range(2))},
    active_connections=[],
    phase='forward',
    step_desc=f'Step 9: Output produced (V₁, V₂)\nComputing loss',
    loss_val=loss_val
))

print("  Backward pass frames...")

frames.append(create_animation_frame(
    active_layer=4,
    active_neurons={4: list(range(2))},
    active_connections=[],
    phase='backward',
    step_desc='Step 10: Backpropagation starts at Output layer\nComputing gradients of loss w.r.t. outputs',
    loss_val=loss_val
))

sample_connections_4_3_back = [(3, i, 4, j) for i in active_fc3[::max(1, len(active_fc3)//20)] for j in range(2)]
frames.append(create_animation_frame(
    active_layer=3,
    active_neurons={4: list(range(2))},
    active_connections=sample_connections_4_3_back,
    phase='backward',
    step_desc='Step 11',
    loss_val=loss_val
))

frames.append(create_animation_frame(
    active_layer=3,
    active_neurons={3: active_fc3},
    active_connections=[],
    phase='backward',
    step_desc='Step 12',
    loss_val=loss_val
))

sample_connections_3_2_back = [(2, i, 3, j) for i in active_fc2[::max(1, len(active_fc2)//20)] 
                                for j in active_fc3[::max(1, len(active_fc3)//20)]]
frames.append(create_animation_frame(
    active_layer=2,
    active_neurons={3: active_fc3},
    active_connections=sample_connections_3_2_back,
    phase='backward',
    step_desc='Step 13',
    loss_val=loss_val
))

frames.append(create_animation_frame(
    active_layer=2,
    active_neurons={2: active_fc2},
    active_connections=[],
    phase='backward',
    step_desc='Step 14',
    loss_val=loss_val
))

sample_connections_2_1_back = [(1, i, 2, j) for i in active_fc1[::max(1, len(active_fc1)//20)] 
                                for j in active_fc2[::max(1, len(active_fc2)//20)]]
frames.append(create_animation_frame(
    active_layer=1,
    active_neurons={2: active_fc2},
    active_connections=sample_connections_2_1_back,
    phase='backward',
    step_desc='Step 15',
    loss_val=loss_val
))

frames.append(create_animation_frame(
    active_layer=1,
    active_neurons={1: active_fc1},
    active_connections=[],
    phase='backward',
    step_desc='Step 16',
    loss_val=loss_val
))

sample_connections_1_0_back = [(0, i, 1, j) for i in range(4) for j in active_fc1[::max(1, len(active_fc1)//20)]]
frames.append(create_animation_frame(
    active_layer=0,
    active_neurons={1: active_fc1},
    active_connections=sample_connections_1_0_back,
    phase='backward',
    step_desc='Step 17',
    loss_val=loss_val
))

frames.append(create_animation_frame(
    active_layer=0,
    active_neurons={0: list(range(4))},
    active_connections=[],
    phase='backward',
    step_desc='Step 18',
    loss_val=loss_val
))


frames = [frames[0]] * 3 + frames + [frames[-1]] * 3

try:
    frames[0].save(
        'neural_network_animation.gif',
        save_all=True,
        append_images=frames[1:],
        duration=800, 
        loop=0
    )

except Exception as e:
    print(f"✗ Error: {e}")
