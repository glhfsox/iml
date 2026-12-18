"""ResNet-34 speaker embedder trained from scratch with a triplet loss; used by app/demo.py.

The folder's only artifact is ``model.pt`` (gitignored): weights, the centroids of the allowed
speakers, the validation threshold and the val / test metrics. ``app.demo.load_bundle`` builds it
on first use from the training run. See app/models/README.md.
"""
