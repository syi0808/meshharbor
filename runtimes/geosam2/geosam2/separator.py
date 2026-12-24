"""Select a part of a model with clicks, and separate it."""

from pathlib import Path

import numpy as np

from geosam2 import lift, tracker
from geosam2.glb import Source
from geosam2.views import COUNT, IMAGE_SIZE, Views

MAX_CLICKS = 16
# A selection of fewer pixels is a failed one.
MIN_PIXELS = 64


class SelectionError(ValueError):
    """Other clicks may work better."""


class Separator:
    """Remembers what the network saw in the views of the latest model, because
    looking at a view takes much longer than answering a click."""

    def __init__(self, network):
        self.network = network
        self.views = None
        self.seen = {}

    def _look(self, index):
        if index not in self.seen:
            normals, view = self.views.read(index)
            self.seen[index] = view, self.network.encode(normals, view.positions())
        return self.seen[index]

    def select(self, views, view, include, exclude=()):
        """The mask of the part in one view. `views` is the directory of a model's
        views, and clicks are pixels as (x, y) on the part or beside it."""
        clicks = [*include, *exclude]
        if (view not in range(COUNT) or not include or len(clicks) > MAX_CLICKS
                or not all(0 <= axis < IMAGE_SIZE for x, y in clicks for axis in (x, y))):
            raise ValueError(f"Use 1 to {MAX_CLICKS} clicks within one of the {COUNT} views.")
        if self.views is None or self.views.root != Path(views):
            self.seen = {}
            self.views = Views(views)
        _, features = self._look(view)
        mask = tracker.select(self.network, features, clicks, [1] * len(include) + [0] * len(exclude))
        if np.count_nonzero(mask) < MIN_PIXELS:
            raise SelectionError("No part was found there. Try a different or more specific click.")
        return mask

    def separate(self, views, view, include, exclude=()):
        """The GLB file with the part and the rest as two meshes, and a report."""
        source = Source(Path(views) / "mesh.glb")
        mask = self.select(views, view, include, exclude)
        masks = tracker.follow(self.network, lambda index: self._look(index)[1], view, mask)
        corners = self.views.place(source.positions[source.faces])
        labels = lift.label_triangles(corners, [self._look(index)[0] for index in range(COUNT)], masks)
        part = labels == lift.PART
        if part.all() or not part.any():
            raise SelectionError("The selection covers all or none of the model. Try different clicks.")
        binary, report = source.export(part.astype(np.uint8))
        return binary, {"unobserved_triangles": int(np.count_nonzero(labels == lift.UNSEEN)), **report}
