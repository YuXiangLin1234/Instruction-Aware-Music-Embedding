"""musim: inference code for the zero-shot baselines of instruction-guided music similarity.

    task directory (meta.json / items.jsonl / instances.jsonl)
      + similarity model (musim.models)  -->  evaluator (musim.evaluate)  -->  results

Task directories are produced by scripts/baselines/prepare_tasks.py (MGPHot, MagnaTagATune)
or shipped with the data (MTG-Jamendo v2). Importing this package registers every model.
"""

from . import models, tasks  # noqa: F401  (side effect: registration)
