import threading
from traitlets import HasTraits, Any

class CapImage(threading.Thread, HasTraits):
    _value = Any()
    def __init__(self, cap_image=None):
        super().__init__(daemon=True)
        self._value = cap_image
        self._lock = threading.Lock()

    # Read safely via property: x.value
    @property
    def value(self):
        return self._value

    # Write safely via property: x.value = 20
    @value.setter
    def value(self, new_val):
        with self._lock:
            self._value = new_val

    # Supports: print(shared_x)
    def __repr__(self):
        with self._lock:
            return repr(self._value)


class DisplayImage(threading.Thread, HasTraits):
    _value = Any()
    def __init__(self, display_image=None):
        super().__init__(daemon=True)
        self._value = display_image
        self._lock = threading.Lock()

    # Read safely via property: x.value
    @property
    def value(self):
        return self._value

    # Write safely via property: x.value = 20
    @value.setter
    def value(self, new_val):
        with self._lock:
            self._value = new_val

    # Supports: print(shared_x)
    def __repr__(self):
        with self._lock:
            return repr(self._value)
