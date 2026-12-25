# Synthetic waste images

The bundled images exercise the [classifier](../README.md) with a balanced 80/20 split. Each folder name supplies the label.

| Split | Biodegradable | Non-biodegradable | Use |
| --- | ---: | ---: | --- |
| Training | [40 images](train/biodegradable) | [40 images](train/non_biodegradable) | Estimate the two class prototypes |
| Validation | [10 images](validation/biodegradable) | [10 images](validation/non_biodegradable) | Check predictions on held-out examples |

## Adding photographs

Place image files directly inside the corresponding class folders. The [loader](../src/features.py) accepts JPEG, PNG, WebP and BMP images. The [training script](../src/train_model.py) scans only the training folders and needs readable examples of both classes.

Keep all photographs of the same physical object in one split. Separate synthetic and real-world results so a change in the mix of images cannot hide a drop in performance.

Run `python src/train_model.py` from the repository root to rebuild the model. Check the reported class counts, then follow the [validation instructions](../docs/validation.md).
