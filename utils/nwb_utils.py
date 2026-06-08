"""
My utils for conveniently interfacing with NWB
"""

def add_getitem_nwbseries(cls):
    """
    Add __getitem__, shape and dtype properties to NWB TimeSeries so it feels more like NumPy
    
    Chat GBD is brilliant
    """
    class SubclassWithGetItem():
        def __init__(self, obj, dtype=None):
            assert isinstance(obj, cls)
            self.obj = obj
            if hasattr(obj, "conversion") and obj.conversion != 1.0:
                self._wrapped_gain = obj.conversion
            else:
                self._wrapped_gain = None
            if hasattr(obj, "offset") and obj.offset != 0.0:
                self._wrapped_offset = obj.offset 
            else:
                self._wrapped_offset = None
            self.dtype = dtype
        
        def __getitem__(self, key):
            d = self.obj.data[key]
            if self._wrapped_gain is not None:
                d = d * self._wrapped_gain
            if self._wrapped_offset is not None:
                d = d + self._wrapped_offset
            if self.dtype is not None:
                d = d.astype(self.dtype)
            return d
        
        def __repr__(self):
            return "SubclassWithGetItem - Wrapped around %s object:\n%s"%(type(self.obj), str(self.obj))

        @property
        def shape(self):
            return self.obj.data.shape
        
        @property
        def stored_dtype(self):
            return self.obj.data.dtype

    return SubclassWithGetItem

