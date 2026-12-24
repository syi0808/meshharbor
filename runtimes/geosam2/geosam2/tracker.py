"""Follow a selected part through the views of a model.

GeoSAM2 treats the views like the frames of a video. A network answers for one
view with `(scores, memory, pointer)`: the score of every pixel, and what it
remembers of the view for the next ones.
"""

from geosam2.config import MEMORY_SLOTS
from geosam2.views import COUNT


def select(network, features, points, labels):
    """The mask of the part in the view that was clicked on.

    As upstream does, the network looks at the view again with the memory of its
    first answer, which makes the mask more complete.
    """
    _, memory, pointer = network.click(features, points, labels)
    scores, _, _ = network.track(features, [(MEMORY_SLOTS - 1, memory)], [(1, pointer)], span=1)
    return scores > 0


def follow(network, features, start, mask):
    """The part's mask in every view. `features(view)` has the features of one."""
    _, memory, pointer = network.show(features(start), mask)
    # The view of the mask is frame `start`, and is then tracked like the others.
    frames = COUNT + 1
    seen, pointers = {}, {start: pointer}
    masks = [None] * COUNT
    for step in range(COUNT):
        frame, view = (start + 1 + step) % frames, (start + step) % COUNT
        memories = [(MEMORY_SLOTS - 1, memory)]
        for back in range(1, MEMORY_SLOTS):
            if (frame - back) % frames in seen:
                memories.append((back - 1, seen[(frame - back) % frames]))
        # Unlike memories, upstream takes pointers only from frames with a lower number.
        earlier = [(frame - other, pointer) for other, pointer in pointers.items() if other < frame]
        scores, seen[frame], pointers[frame] = network.track(features(view), memories, earlier, span=COUNT)
        masks[view] = scores > 0
    return masks
