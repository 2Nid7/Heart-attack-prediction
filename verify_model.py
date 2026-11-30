import label_image
import os

# Path to a hypertension image
# Using relative path assuming running from capstone root
test_image = r"dataset_hypertension/Hypertension/1024_left.jpg"

if not os.path.exists(test_image):
    print(f"Error: Test image not found at {test_image}")
else:
    print(f"Testing model on: {test_image}")
    try:
        # label_image.main returns (label, score)
        prediction, score = label_image.main(test_image)
        print(f"Prediction: {prediction}, Confidence: {score:.2f}")
    except Exception as e:
        print(f"Error during prediction: {e}")
