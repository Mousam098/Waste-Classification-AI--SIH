# Checking the saved waste classifier

The [training set](../dataset/train) has 40 synthetic images per class. The [validation set](../dataset/validation) has 10 per class. Run the following Python code from the repository root after installing the dependencies.

```python
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from predict import predict_waste

counts = Counter()
for path in sorted(Path("dataset/validation").glob("*/*")):
    result = predict_waste(path)
    assert result["is_trained"], "Expected the saved model"
    counts[path.parent.name, result["class_key"]] += 1
print(counts)
```

The first key in each pair is the directory label. The second is the prediction. The assertion catches an accidental run with fallback prototypes.

| Directory label | Predicted biodegradable | Predicted non-biodegradable |
| --- | ---: | ---: |
| Biodegradable | 10 | 0 |
| Non-biodegradable | 0 | 10 |

This is a regression check for the [bundled model](../models/waste_model.json). A useful follow-up would hold all photographs of a particular object in the same split and report errors separately for each material and lighting condition.
