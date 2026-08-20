# Evaluation

Reusable deployment code lives here. `model_loader.py` reconstructs ResNet-18 and loads the final checkpoint; `preprocessing.py` applies RGB conversion, 224 x 224 resize, tensor conversion, and ImageNet normalization; `inference.py` returns the predicted class and four probabilities; `xai.py` generates Grad-CAM at `layer4[-1].conv2`.
