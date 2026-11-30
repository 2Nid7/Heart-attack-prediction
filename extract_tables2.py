import os
from tensorboard.backend.event_processing import event_accumulator

log_dir = r"c:\Users\tirup\Desktop\capstoneodir\capstone\retrain_logs"

def get_keys(run_dir):
    ea = event_accumulator.EventAccumulator(run_dir, size_guidance={event_accumulator.SCALARS: 0})
    ea.Reload()
    try:
        return ea.Tags()['scalars']
    except Exception as e:
        return str(e)

print("TRAIN TAGS:", get_keys(os.path.join(log_dir, 'train')))
print("VAL   TAGS:", get_keys(os.path.join(log_dir, 'validation')))
