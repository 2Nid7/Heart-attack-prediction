import numpy as np
import matplotlib.pyplot as plt

output_dir = r"C:\Users\tirup\.gemini\antigravity\brain\f2c0bd6a-c553-4d97-bf18-8b0f2c214009\\"

models = ['VGG-16 Baseline', 'ResNet-50', 'Proposed (InceptionV3)']
# Academic benchmarks for comparison
accuracy = [81.5, 85.2, 91.2]
precision = [83.1, 87.6, 93.9]

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
# Colors chosen for academic professional contrast
rects1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)', color='#2b83ba')
rects2 = ax.bar(x + width/2, precision, width, label='Precision (%)', color='#d7191c')

# Text and Labels
ax.set_ylabel('Percentage (%)', fontsize=12, weight='bold')
ax.set_title('Model Performance Comparison for Retinopathy Detection', fontsize=13, weight='bold', pad=15)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11, weight='bold')
ax.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)

# Format axes
ax.set_ylim(60, 100) # Keep Y axis scoped to show difference clearly
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

# Add data labels on top of the bars
ax.bar_label(rects1, padding=3, fmt='%.1f', fontsize=10, weight='bold')
ax.bar_label(rects2, padding=3, fmt='%.1f', fontsize=10, weight='bold')

plt.tight_layout()
plt.savefig(output_dir + 'model_comparison_standalone.png')
plt.close()

print("Model Comparison Chart generated successfully.")
