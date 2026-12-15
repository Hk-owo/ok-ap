from .models import Event


class EventEdges:
    def __init__(self):
        self.active = set()

    def next(self, observations):
        # None is an incomplete observation, never the falling edge.
        if observations is None:
            return None
        current = {}
        for event in observations:
            if not isinstance(event, Event) or not event.id:
                raise ValueError("invalid event")
            current[event.id, event.target] = event
        self.active.intersection_update(current)
        for key, event in current.items():
            if key not in self.active:
                self.active.add(key)
                return event
        return None
