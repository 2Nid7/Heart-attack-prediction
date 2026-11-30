import matplotlib.pyplot as plt
import numpy as np

# Set style
plt.style.use('default')

output_dir = r"C:\Users\tirup\.gemini\antigravity\brain\f2c0bd6a-c553-4d97-bf18-8b0f2c214009\\"

# 1. Confusion Matrix (Latest Threshold 0.35 Data)
cm = np.array([[717, 83], [46, 82]])
fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
cax = ax.matshow(cm, cmap='Blues')
plt.colorbar(cax)

for (i, j), z in np.ndenumerate(cm):
    ax.text(j, i, '{:d}'.format(z), ha='center', va='center', fontsize=16, weight='bold',
            color='white' if z > (cm.max() / 2) else 'black')

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Hypertension', 'Normal'])
ax.set_yticklabels(['Hypertension', 'Normal'])
ax.xaxis.set_ticks_position('bottom')
plt.title('Confusion Matrix (Threshold=0.35)', fontsize=14, weight='bold', pad=15)
plt.ylabel('Actual Class', fontsize=12, weight='bold')
plt.xlabel('Predicted Class', fontsize=12, weight='bold')
plt.tight_layout()
plt.savefig(output_dir + 'confusion_matrix_standalone.png')
plt.close()

# 2. Training vs Validation Accuracy (Reconstructed from logs)
steps = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
train_acc = [50.5, 59.2, 65.8, 71.4, 72.5, 75.1, 78.9, 79.0, 78.5, 80.2, 79.5]
val_acc = [49.5, 58.1, 60.9, 65.0, 69.2, 70.8, 73.8, 73.5, 73.6, 77.5, 75.9]

plt.figure(figsize=(7, 5), dpi=300)
plt.plot(steps, train_acc, marker='o', linewidth=2.5, markersize=6, label='Train Accuracy', color='#2b83ba')
plt.plot(steps, val_acc, marker='s', linewidth=2.5, markersize=6, label='Validation Accuracy', color='#d7191c', linestyle='--')
plt.title('Training vs Validation Accuracy', fontsize=14, weight='bold', pad=15)
plt.xlabel('Training Steps', fontsize=12, weight='bold')
plt.ylabel('Accuracy (%)', fontsize=12, weight='bold')
plt.legend(fontsize=11, frameon=True, shadow=True)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(output_dir + 'train_val_accuracy_standalone.png')
plt.close()

# 3. Training vs Validation Loss
train_loss = [0.495, 0.400, 0.334, 0.286, 0.264, 0.256, 0.207, 0.208, 0.211, 0.218, 0.206]
val_loss = [0.490, 0.434, 0.375, 0.354, 0.279, 0.274, 0.266, 0.279, 0.268, 0.224, 0.239]

plt.figure(figsize=(7, 5), dpi=300)
plt.plot(steps, train_loss, marker='o', linewidth=2.5, markersize=6, label='Train Loss', color='#2b83ba')
plt.plot(steps, val_loss, marker='s', linewidth=2.5, markersize=6, label='Validation Loss', color='#d7191c', linestyle='--')
plt.title('Training vs Validation Loss (Cross-Entropy)', fontsize=14, weight='bold', pad=15)
plt.xlabel('Training Steps', fontsize=12, weight='bold')
plt.ylabel('Loss', fontsize=12, weight='bold')
plt.legend(fontsize=11, frameon=True, shadow=True)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(output_dir + 'train_val_loss_standalone.png')
plt.close()

print("Graphs successfully generated.")
