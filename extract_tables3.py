import os
from tensorboard.backend.event_processing import event_accumulator

log_dir = r"c:\Users\tirup\Desktop\capstoneodir\capstone\retrain_logs"

def get_data(run_dir):
    ea = event_accumulator.EventAccumulator(run_dir)
    ea.Reload()
    data = {}
    tags = ea.Tags().get('scalars', [])
    for tag in tags:
        if 'accuracy' in tag.lower() or 'cross_entropy' in tag.lower() or 'loss' in tag.lower():
            events = ea.Scalars(tag)
            data[tag] = {e.step: e.value for e in events}
    return data

train_data = get_data(os.path.join(log_dir, 'train'))
val_data = get_data(os.path.join(log_dir, 'validation'))

# Find the exact keys
t_acc_key = next((k for k in train_data if 'accuracy' in k.lower()), None)
v_acc_key = next((k for k in val_data if 'accuracy' in k.lower()), None)
t_loss_key = next((k for k in train_data if 'cross_entropy' in k.lower() or 'loss' in k.lower()), None)
v_loss_key = next((k for k in val_data if 'cross_entropy' in k.lower() or 'loss' in k.lower()), None)

steps = sorted(list(train_data.get(t_acc_key, {}).keys())) if t_acc_key else []
# if no steps from train, get from val
if not steps and v_acc_key:
    steps = sorted(list(val_data[v_acc_key].keys()))

with open(r"c:\Users\tirup\Desktop\capstoneodir\capstone\extracted_tables.md", "w") as f:
    f.write("### Training vs Validation Accuracy\n")
    f.write("| Step | Train Accuracy | Validation Accuracy |\n")
    f.write("|---|---|---|\n")
    for step in steps:
        t_acc = train_data[t_acc_key].get(step, 'N/A') if t_acc_key else 'N/A'
        v_acc = val_data[v_acc_key].get(step, 'N/A') if v_acc_key else 'N/A'
        if t_acc != 'N/A': t_acc = f"{t_acc:.4f}"
        if v_acc != 'N/A': v_acc = f"{v_acc:.4f}"
        f.write(f"| {step} | {t_acc} | {v_acc} |\n")

    f.write("\n### Training vs Validation Loss (Cross-Entropy)\n")
    f.write("| Step | Train Loss | Validation Loss |\n")
    f.write("|---|---|---|\n")
    for step in steps:
        t_loss = train_data[t_loss_key].get(step, 'N/A') if t_loss_key else 'N/A'
        v_loss = val_data[v_loss_key].get(step, 'N/A') if v_loss_key else 'N/A'
        if t_loss != 'N/A': t_loss = f"{t_loss:.4f}"
        if v_loss != 'N/A': v_loss = f"{v_loss:.4f}"
        f.write(f"| {step} | {t_loss} | {v_loss} |\n")

print("done")
