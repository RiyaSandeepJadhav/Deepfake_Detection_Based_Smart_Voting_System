Deepfake Dataset Layout (Recommended)

This project uses an image-based deepfake detector.

Create folders exactly like this:

project/dataset/
  deepfake_dataset/
    train/
      real/
      fake/
    val/               (optional)
      real/
      fake/
    test/              (for evaluation only)
      real/
      fake/

Notes
- Put ONLY real images in real/ and ONLY fake (deepfake) images in fake/
- Use clear face images (front-facing preferred). More variety is better.
- Keep train and test separate. Do NOT mix test images into train.

Train
- Run from the project folder:
  python models/train_deepfake.py

Outputs
- project/dataset/deepfake_model.h5   (full model; app loads this first)
- project/dataset/deepfake_cnn.h5     (weights; fallback)
- project/dataset/training_report.json

Evaluate (Confusion Matrix + ROC)
- Put test images in:
  project/dataset/deepfake_dataset/test/real
  project/dataset/deepfake_dataset/test/fake

- Then run:
  python models/evaluate_deepfake.py

If you see: ModuleNotFoundError: No module named 'cv2'
- Install requirements:
  pip install -r requirements.txt
