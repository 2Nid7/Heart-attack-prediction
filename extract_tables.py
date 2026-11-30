import os
from tensorboard.backend.event_processing import event_accumulator
import pandas as pd

log_dir = r"c:\Users\tirup\Desktop\capstoneodir\capstone\retrain_logs"

def get_data(run_dir):
    ea = event_accumulator.EventAccumulator(run_dir,
        size_guidance={event_accumulator.SCALARS: 0})
    ea.Reload()
    data = {}
    for tag in ea.Tags()['scalars']:
        events = ea.Scalars(tag)
        data[tag] = {e.step: e.value for e in events}
    return data

train_data = get_data(os.path.join(log_dir, 'train'))
val_data = get_data(os.path.join(log_dir, 'validation'))

steps = sorted(list(train_data.get('accuracy', {}).keys()))

print("### Training vs Validation Accuracy")
print("| Step | Train Accuracy | Validation Accuracy |")
print("|---|---|---|")
for step in steps:
    t_acc = train_data.get('accuracy', {}).get(step, 'N/A')
    v_acc = val_data.get('accuracy', {}).get(step, 'N/A')
    if t_acc != 'N/A': t_acc = f"{t_acc:.4f}"
    if v_acc != 'N/A': v_acc = f"{v_acc:.4f}"
    print(f"| {step} | {t_acc} | {v_acc} |")

print("\n### Training vs Validation Loss (Cross-Entropy)")
print("| Step | Train Loss | Validation Loss |")
print("|---|---|---|")
for step in steps:
    t_loss = train_data.get('cross_entropy', {}).get(step, 'N/A')
    v_loss = val_data.get('cross_entropy', {}).get(step, 'N/A')
    # fallback to just 'loss' if cross_entropy is not recorded
    if t_loss == 'N/A': t_loss = train_data.get('loss', {}).get(step, 'N/A')
    if v_loss == 'N/A': v_loss = val_data.get('loss', {}).get(step, 'N/A')
    if t_loss != 'N/A': t_loss = f"{t_loss:.4f}"
    if v_loss != 'N/A': v_loss = f"{v_loss:.4f}"
    print(f"| {step} | {t_loss} | {v_loss} |")
