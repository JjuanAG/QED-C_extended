import matplotlib.pyplot as plt

_storage_bar = {"fig": None, "axes": None}
_storage_volumetric = {"fig": None, "axes": None}

def save_plt_objects(obj, storage_type="bar"):
    """Extracts the full figure and ALL axes from matplotlib's global state."""
    if obj is plt:
        if storage_type == "bar":
            _storage_bar["fig"] = plt.gcf()
            _storage_bar["axes"] = plt.gcf().axes  # Gets the list of all axes objects
        elif storage_type == "volumetric":
            _storage_volumetric["fig"] = plt.gcf()
            _storage_volumetric["axes"] = plt.gcf().axes  # Gets the list of all axes objects
    else:
        # Fallback if you pass something else
        pass

def get_plt_objects(storage_type="bar"):
    if storage_type == "bar":
        return _storage_bar["fig"], _storage_bar["axes"]
    elif storage_type == "volumetric":
        return _storage_volumetric["fig"], _storage_volumetric["axes"]